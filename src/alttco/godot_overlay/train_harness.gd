extends Node

# Headless multi-agent training & Go-Explore harness for ALTTCO TAS.
# Each agent runs inside its own isolated SubViewport(own_world_2d=true) with
# UPDATE_DISABLED, synchronized at strict 60 Hz (--fixed-fps 60).
#
# Binary IPC protocol (little-endian):
#   Header: uint8 cmd, uint32 payload_len
#   CMD_STEP     (1): uint8 repeat, uint8[N] actions
#   CMD_RESET    (2): uint16 count, uint16[count] agent_ids
#   CMD_SNAPSHOT (3): uint16 agent_id  -> replies raw snapshot blob
#   CMD_RESTORE  (4): uint16 agent_id, blob -> replies uint8 ok
#   CMD_CLOSE    (5): quits cleanly
#   CMD_HELLO    (0): replies uint16 num_agents, uint16 num_mutable_tiles

const CMD_HELLO := 0
const CMD_STEP := 1
const CMD_RESET := 2
const CMD_SNAPSHOT := 3
const CMD_RESTORE := 4
const CMD_CLOSE := 5

const PLAYER_SCENE_PATH := "res://scenes/player.tscn"
const LEVEL_SCENE_PATH := "res://scenes/level.tscn"
const SPAWN_POS := Vector2(-65, -3)

var _peer: StreamPeerTCP = null
var _port: int = 0
var _num_agents: int = 4

var _level_scene: PackedScene
var _player_scene: PackedScene

# Per-agent dicts
var _agents: Array = []
var _waiting_for_step: bool = false
var _repeat_rem: int = 0
var _active_actions: PackedByteArray = PackedByteArray()
var _in_step_reply_pending: bool = false
var _ready_done: bool = false
var _reply_sp: StreamPeerBuffer = StreamPeerBuffer.new()


func _ready() -> void:
	_reply_sp.big_endian = false
	process_priority = 1000
	get_tree().set_meta("tas_disable_scene_change", true)
	Engine.physics_ticks_per_second = 60

	_parse_args()
	_silence_autoload_music()

	_level_scene = load(LEVEL_SCENE_PATH)
	_player_scene = load(PLAYER_SCENE_PATH)

	for i in range(_num_agents):
		_agents.append(_create_agent(i))

	_connect_ipc()
	_ipc_loop()
	_ready_done = true


func _parse_args() -> void:
	var args := OS.get_cmdline_user_args()
	var i := 0
	while i < args.size():
		var a := args[i]
		if a == "--port" and i + 1 < args.size():
			_port = int(args[i + 1])
			i += 2
		elif a == "--agents" and i + 1 < args.size():
			_num_agents = max(1, int(args[i + 1]))
			i += 2
		else:
			i += 1


func _silence_autoload_music() -> void:
	var music := get_node_or_null("/root/Music")
	if music != null and music is AudioStreamPlayer:
		music.stop()
		music.autoplay = false


func _strip_headless_overhead(node: Node) -> void:
	if node is AudioStreamPlayer:
		var asp := node as AudioStreamPlayer
		asp.stop()
		asp.autoplay = false
		asp.volume_db = -80.0
		asp.process_mode = Node.PROCESS_MODE_DISABLED
	elif node is CPUParticles2D:
		var cp := node as CPUParticles2D
		cp.emitting = false
		cp.visible = false
		cp.process_mode = Node.PROCESS_MODE_DISABLED
	elif node is GPUParticles2D:
		var gp := node as GPUParticles2D
		gp.emitting = false
		gp.visible = false
		gp.process_mode = Node.PROCESS_MODE_DISABLED
	for c in node.get_children():
		_strip_headless_overhead(c)


func _create_agent(agent_id: int) -> Dictionary:
	var sv := SubViewport.new()
	sv.name = "AgentVP_%d" % agent_id
	sv.world_2d = World2D.new()
	sv.render_target_update_mode = SubViewport.UPDATE_DISABLED
	sv.size = Vector2i(1, 1)
	sv.disable_3d = true
	add_child(sv)

	var level := _level_scene.instantiate()
	sv.add_child(level)

	# Synchronously instantiate all SpecialTiles before Frame 0
	var special_tiles: TileMapLayer = level.get_node("SpecialTiles")
	special_tiles.update_internals()

	# Free purely decorative nodes with zero script references
	for deco_path in ["ParallaxBackground", "bkg", "Snow", "Camera2D/Snow"]:
		var deco := level.get_node_or_null(deco_path)
		if deco != null:
			deco.queue_free()

	# Disable Camera2D and SpeedrunTimer ticks (keep nodes alive for references)
	var cam := level.get_node_or_null("Camera2D")
	if cam != null:
		if cam is Camera2D:
			(cam as Camera2D).enabled = false
		cam.process_mode = Node.PROCESS_MODE_DISABLED
	var srt := level.get_node_or_null("Ui stuff/SpeedrunTimer")
	if srt != null:
		srt.process_mode = Node.PROCESS_MODE_DISABLED

	# Keep player directly from level.tscn for initial spawn parity
	var player := level.get_node("Player")
	player.tas_use_virtual_input = true
	player.tas_mask = 0
	player.tas_prev_mask = 0
	var freeze_timer: Timer = player.get_node("FreezeTimer")

	var game_end := level.get_node("GameEnd")

	# Index ALL special tiles deterministically by (cx, cy, type_code)
	# Matching Python level_inspector.py sorting: (round(x/8 - 0.5), round(y/8 - 0.5), scene_id)
	var all_special := []
	for child in special_tiles.get_children():
		var pos: Vector2 = child.position
		var cx := int(floor(pos.x / 8.0))
		var cy := int(floor(pos.y / 8.0))
		var scene_id := _detect_tile_type(child)
		if scene_id == 0:
			continue
		var anim_player: AnimationPlayer = child.get_node_or_null("AnimationPlayer")
		var static_body: StaticBody2D = child.get_node_or_null("StaticBody2D")
		var def_layer := static_body.collision_layer if static_body != null else 0
		var def_mask := (child as Area2D).collision_mask if child is Area2D else 0
		all_special.append({
			"node": child,
			"scene_id": scene_id,
			"cx": cx,
			"cy": cy,
			"anim": anim_player,
			"static_body": static_body,
			"def_layer": def_layer,
			"def_mask": def_mask,
			"anim_name": "freeze" if scene_id == 2 else ("poof" if scene_id == 5 else ("bjoing" if scene_id == 6 else "")),
		})

	all_special.sort_custom(func(a, b):
		if a["cx"] != b["cx"]:
			return a["cx"] < b["cx"]
		if a["cy"] != b["cy"]:
			return a["cy"] < b["cy"]
		return a["scene_id"] < b["scene_id"]
	)

	var active_mutable: Dictionary = {}
	var mutable_indices: Array = []
	for idx in range(all_special.size()):
		var t: Dictionary = all_special[idx]
		if t["anim"] != null:
			mutable_indices.append(idx)
			var anim_p: AnimationPlayer = t["anim"]
			var tile_idx: int = idx
			anim_p.animation_started.connect(func(anim_name: StringName) -> void:
				if anim_name != &"RESET":
					active_mutable[tile_idx] = true
			)
			anim_p.animation_finished.connect(func(_anim_name: StringName) -> void:
				active_mutable.erase(tile_idx)
			)

	_strip_headless_overhead(level)

	return {
		"id": agent_id,
		"sv": sv,
		"level": level,
		"player": player,
		"freeze_timer": freeze_timer,
		"game_end": game_end,
		"special": all_special,
		"mutable_indices": mutable_indices,
		"active_mutable": active_mutable,
		"reconnect_body_entered": [],
		"frame": 0,
		"completed": false,
		"just_completed": false,
		"freeze_count": 0,
		"was_frozen": false,
		"peak_speed": 0.0,
		"step_done": false,
	}


func _detect_tile_type(node: Node) -> int:
	var s: Variant = node.get_script()
	if s == null:
		return 0
	var p: String = s.resource_path
	if p.ends_with("water_block.gd"):
		return 2
	elif p.ends_with("fireplace.gd"):
		return 3
	elif p.ends_with("freezer_block.gd"):
		return 4
	elif p.ends_with("cloud_block.gd"):
		return 5
	elif p.ends_with("spring.gd"):
		return 6
	return 0


func _connect_ipc() -> void:
	_peer = StreamPeerTCP.new()
	var err := _peer.connect_to_host("127.0.0.1", _port)
	if err != OK:
		push_error("Failed to initiate TCP connect to 127.0.0.1:%d (err=%d)" % [_port, err])
		get_tree().quit(1)
		return
	var tries := 0
	while tries < 5000:
		_peer.poll()
		var st := _peer.get_status()
		if st == StreamPeerTCP.STATUS_CONNECTED:
			_peer.set_no_delay(true)
			return
		elif st == StreamPeerTCP.STATUS_ERROR:
			push_error("TCP connect error to 127.0.0.1:%d" % _port)
			get_tree().quit(1)
			return
		OS.delay_usec(1000)
		tries += 1
	push_error("TCP connect timeout to 127.0.0.1:%d" % _port)
	get_tree().quit(1)


func _read_exact(n: int) -> PackedByteArray:
	var out := PackedByteArray()
	if n == 0:
		return out
	out.resize(n)
	var offset := 0
	var wait_us: int = 20
	while offset < n:
		_peer.poll()
		var st := _peer.get_status()
		if st != StreamPeerTCP.STATUS_CONNECTED:
			return PackedByteArray()
		var avail := _peer.get_available_bytes()
		if avail > 0:
			wait_us = 20
			var want: int = mini(avail, n - offset)
			var res := _peer.get_data(want)
			if res[0] != OK:
				return PackedByteArray()
			var chunk: PackedByteArray = res[1]
			for j in range(chunk.size()):
				out[offset + j] = chunk[j]
			offset += chunk.size()
		else:
			OS.delay_usec(wait_us)
			wait_us = mini(500, wait_us * 2)
	return out


func _write_all(buf: PackedByteArray) -> bool:
	var err := _peer.put_data(buf)
	return err == OK


func _flush_reconnects(agent: Dictionary) -> void:
	var pending: Array = agent["reconnect_body_entered"]
	if pending.is_empty():
		return
	for area in pending:
		if is_instance_valid(area):
			var cb := Callable(area, "_on_body_entered")
			if not area.body_entered.is_connected(cb):
				area.body_entered.connect(cb)
	pending.clear()


func _reset_agent(agent: Dictionary) -> void:
	_reset_agent_at(agent, SPAWN_POS)


func _reset_agent_at(agent: Dictionary, spawn_pos: Vector2) -> void:
	_flush_reconnects(agent)
	var level: Node = agent["level"]
	var old_player: Node = agent["player"]
	if old_player != null:
		level.remove_child(old_player)
		old_player.free()

	var new_player := _player_scene.instantiate()
	new_player.name = "Player"
	new_player.position = spawn_pos
	new_player.tas_use_virtual_input = true
	new_player.tas_mask = 0
	new_player.tas_prev_mask = 0
	level.add_child(new_player)
	_strip_headless_overhead(new_player)
	agent["player"] = new_player
	agent["freeze_timer"] = new_player.get_node("FreezeTimer")
	var active_mutable: Dictionary = agent["active_mutable"]
	active_mutable.clear()

	# Reset all mutable special tiles to default state
	var all_special: Array = agent["special"]
	for idx in agent["mutable_indices"]:
		var t: Dictionary = all_special[idx]
		var anim: AnimationPlayer = t["anim"]
		if anim.is_playing() or anim.assigned_animation != "":
			anim.stop()
			if anim.has_animation("RESET"):
				anim.play("RESET")
				anim.advance(0.0)
				anim.stop()
		if t["static_body"] != null:
			(t["static_body"] as StaticBody2D).collision_layer = int(t["def_layer"])
		var area: Area2D = t["node"]
		area.collision_mask = int(t["def_mask"])

	# Reset GameEnd
	var ge: Area2D = agent["game_end"]
	ge.tas_completed = false
	var ge_anim: AnimationPlayer = ge.get_node_or_null("AnimationPlayer")
	if ge_anim != null:
		ge_anim.stop()
		if ge_anim.has_animation("RESET"):
			ge_anim.play("RESET")
			ge_anim.advance(0.0)
			ge_anim.stop()

	agent["frame"] = 0
	agent["completed"] = false
	agent["just_completed"] = false
	agent["freeze_count"] = 0
	agent["was_frozen"] = false
	agent["peak_speed"] = 0.0


func _build_snapshot_blob(agent: Dictionary) -> PackedByteArray:
	var p: CharacterBody2D = agent["player"]
	var ft: Timer = agent["freeze_timer"]
	var sp := StreamPeerBuffer.new()
	sp.big_endian = false
	# --- v2-compatible base payload ---
	sp.put_u32(int(agent["frame"]))
	sp.put_double(p.position.x)
	sp.put_double(p.position.y)
	sp.put_double(p.velocity.x)
	sp.put_double(p.velocity.y)
	sp.put_double(float(p.jump_buffer_timer))
	sp.put_double(float(p.coyote_timer))
	var flags := 0
	if p.can_release_jump:
		flags |= 1
	if p.is_frozen:
		flags |= 2
	if p.can_move:
		flags |= 4
	if p.tas_in_fireplace:
		flags |= 8
	if ft.is_stopped():
		flags |= 16
	if bool(agent["completed"]):
		flags |= 32
	if bool(agent["was_frozen"]):
		flags |= 64
	sp.put_u8(flags)
	sp.put_8(int(p.facing_dir))
	sp.put_8(int(p.slide_dir))
	sp.put_u8(int(p.tas_mask))
	sp.put_u8(int(p.tas_prev_mask))
	sp.put_double(float(ft.time_left))
	sp.put_u16(int(agent["freeze_count"]))
	sp.put_double(float(agent["peak_speed"]))

	# Sparse active mutable special tiles (tracked via AnimationPlayer signals)
	var active_entries := []
	var all_special: Array = agent["special"]
	var active_mutable: Dictionary = agent["active_mutable"]
	if not active_mutable.is_empty():
		var keys := active_mutable.keys()
		if keys.size() > 1:
			keys.sort()
		for k in keys:
			var idx: int = int(k)
			var t: Dictionary = all_special[idx]
			var anim: AnimationPlayer = t["anim"]
			if anim.is_playing():
				active_entries.append([idx, float(anim.current_animation_position)])
			else:
				active_mutable.erase(idx)
	sp.put_u16(active_entries.size())
	for e in active_entries:
		sp.put_u16(int(e[0]))
		sp.put_float(float(e[1]))

	# --- v3 high-fidelity trailer (optional; v2 blobs omit this cleanly) ---
	sp.put_u8(0x56) # 'V'
	sp.put_u8(0x33) # '3'
	var v3_flags := 0
	if p.is_on_floor():
		v3_flags |= 1
	if p.is_on_wall():
		v3_flags |= 2
	if p.is_on_ceiling():
		v3_flags |= 4
	sp.put_u8(v3_flags)
	sp.put_double(float(ft.wait_time))
	var wn: Vector2 = p.get_wall_normal() if p.is_on_wall() else Vector2.ZERO
	sp.put_double(wn.x)
	sp.put_double(wn.y)
	sp.put_u16(active_entries.size())
	for e in active_entries:
		sp.put_double(float(e[1]))

	return sp.data_array


func _restore_snapshot_blob(agent: Dictionary, blob: PackedByteArray) -> bool:
	var sp := StreamPeerBuffer.new()
	sp.big_endian = false
	sp.data_array = blob

	var snap_frame := sp.get_u32()
	var px := sp.get_double()
	var py := sp.get_double()
	var vx := sp.get_double()
	var vy := sp.get_double()
	var jbt := sp.get_double()
	var ct := sp.get_double()
	var flags := sp.get_u8()
	var facing := sp.get_8()
	var slide := sp.get_8()
	var tmask := sp.get_u8()
	var tpmask := sp.get_u8()
	var ft_left := sp.get_double()
	var fcount := sp.get_u16()
	var pspeed := sp.get_double()

	var n_active := sp.get_u16()
	var active_entries := []
	for _k in range(n_active):
		var idx := sp.get_u16()
		var anim_pos := sp.get_float()
		active_entries.append([idx, float(anim_pos)])

	# Optional v3 trailer for exact floor/wall state & 64-bit animation positions
	var has_v3 := false
	var was_on_floor := false
	var was_on_wall := false
	var wall_nx := 0.0
	var wall_ny := 0.0
	if sp.get_available_bytes() >= 2:
		var m0 := sp.get_u8()
		var m1 := sp.get_u8()
		if m0 == 0x56 and m1 == 0x33:
			has_v3 = true
			var v3_flags := sp.get_u8()
			was_on_floor = (v3_flags & 1) != 0
			was_on_wall = (v3_flags & 2) != 0
			var _ft_wait := sp.get_double()
			wall_nx = sp.get_double()
			wall_ny = sp.get_double()
			var n_v3 := sp.get_u16()
			for k in range(n_v3):
				var exact_pos := sp.get_double()
				if k < active_entries.size():
					active_entries[k][1] = exact_pos

	# Instantiate player directly at (px, py) so it never touches spawn-area triggers (e.g. spawn Fireplace)
	_reset_agent_at(agent, Vector2(px, py))

	agent["frame"] = snap_frame
	var p: CharacterBody2D = agent["player"]
	p.position = Vector2(px, py)
	p.velocity = Vector2(vx, vy)
	p.jump_buffer_timer = jbt
	p.coyote_timer = ct
	p.can_release_jump = (flags & 1) != 0
	p.is_frozen = (flags & 2) != 0
	p.can_move = (flags & 4) != 0
	p.tas_in_fireplace = (flags & 8) != 0
	var ft_stopped := (flags & 16) != 0
	agent["completed"] = (flags & 32) != 0
	agent["was_frozen"] = (flags & 64) != 0
	p.facing_dir = facing
	p.slide_dir = slide
	p.tas_mask = tmask
	p.tas_prev_mask = tpmask
	agent["freeze_count"] = fcount
	agent["peak_speed"] = pspeed

	var ft: Timer = p.get_node("FreezeTimer")
	if ft_stopped:
		ft.stop()
	else:
		ft.start(maxf(1e-6, ft_left))

	var sprite: AnimatedSprite2D = p.get_node_or_null("AnimatedSprite2D")
	if sprite != null:
		sprite.flip_h = facing < 0

	var ge: Area2D = agent["game_end"]
	ge.tas_completed = bool(agent["completed"])

	# Restore active mutable special tiles (water_block, cloud_block, spring) BEFORE floor/wall probe
	var all_special: Array = agent["special"]
	var active_mutable: Dictionary = agent["active_mutable"]
	var pending_reconnect: Array = agent["reconnect_body_entered"]
	for e in active_entries:
		var idx: int = int(e[0])
		var anim_pos: float = float(e[1])
		if idx < all_special.size():
			var t: Dictionary = all_special[idx]
			var anim: AnimationPlayer = t["anim"]
			var aname: String = t["anim_name"]
			var sid: int = int(t["scene_id"])
			if anim != null and aname != "":
				anim.play(aname)
				anim.seek(anim_pos, true, false)
				active_mutable[idx] = true
			# Explicitly sync deterministic collision state at exact anim_pos
			if sid == 2 and t["static_body"] != null:
				(t["static_body"] as StaticBody2D).collision_layer = 1 if anim_pos < 4.0 else 0
				# Prevent spurious re-trigger resetting freeze timer if frozen player spawns overlapping an already-frozen water_block
				if p.is_frozen and anim_pos > 0.0:
					var wb: Area2D = t["node"]
					if absf(wb.position.x - px) < 16.0 and absf(wb.position.y - py) < 20.0:
						var cb := Callable(wb, "_on_body_entered")
						if wb.body_entered.is_connected(cb):
							wb.body_entered.disconnect(cb)
							pending_reconnect.append(wb)
			elif sid == 5 and t["static_body"] != null:
				(t["static_body"] as StaticBody2D).collision_layer = 0 if anim_pos < 1.5 else 1
			elif sid == 6:
				(t["node"] as Area2D).collision_mask = 0 if anim_pos < 1.0 else 2

	# Sync CharacterBody2D transform & restore pre-tick floor/wall contact state for tick-1 parity
	p.force_update_transform()
	PhysicsServer2D.body_set_state(p.get_rid(), PhysicsServer2D.BODY_STATE_TRANSFORM, p.global_transform)
	var do_floor := was_on_floor if has_v3 else (absf(vy) < 1e-3)
	var do_wall := was_on_wall if has_v3 else false
	if do_floor or do_wall:
		var probe_x := (-wall_nx * 60.0) if (do_wall and absf(wall_nx) > 0.1) else 0.0
		var probe_y := 60.0 if do_floor else 0.0
		if probe_x != 0.0 or probe_y != 0.0:
			p.velocity = Vector2(probe_x, probe_y)
			p.move_and_slide()
			p.position = Vector2(px, py)
			p.velocity = Vector2(vx, vy)
			p.force_update_transform()
			PhysicsServer2D.body_set_state(p.get_rid(), PhysicsServer2D.BODY_STATE_TRANSFORM, p.global_transform)

	return true


func _pack_step_reply() -> PackedByteArray:
	_reply_sp.clear()
	_reply_sp.big_endian = false
	_reply_sp.put_u16(_agents.size())
	for agent in _agents:
		var p: CharacterBody2D = agent["player"]
		var ft: Timer = agent["freeze_timer"]
		_reply_sp.put_u32(int(agent["frame"]))
		_reply_sp.put_float(p.position.x)
		_reply_sp.put_float(p.position.y)
		_reply_sp.put_float(p.velocity.x)
		_reply_sp.put_float(p.velocity.y)
		var flags := 0
		if p.is_on_floor():
			flags |= 1
		if p.is_on_wall():
			flags |= 2
		if p.is_frozen:
			flags |= 4
		if p.can_release_jump:
			flags |= 8
		if p.tas_in_fireplace:
			flags |= 16
		if ft.is_stopped():
			flags |= 32
		if bool(agent["completed"]):
			flags |= 64
		if bool(agent["just_completed"]):
			flags |= 128
		_reply_sp.put_u8(flags)
		_reply_sp.put_8(int(p.facing_dir))
		_reply_sp.put_8(int(p.slide_dir))
		_reply_sp.put_float(0.0 if ft.is_stopped() else float(ft.time_left))
		_reply_sp.put_float(float(p.coyote_timer))
		_reply_sp.put_float(float(p.jump_buffer_timer))
		_reply_sp.put_u16(int(agent["freeze_count"]))
		_reply_sp.put_float(float(agent["peak_speed"]))

		# Sparse active mutable special tiles (id, normalized_progress) via signal tracking
		var active_entries := []
		var all_special: Array = agent["special"]
		var active_mutable: Dictionary = agent["active_mutable"]
		if not active_mutable.is_empty():
			var keys := active_mutable.keys()
			if keys.size() > 1:
				keys.sort()
			for k in keys:
				var idx: int = int(k)
				var t: Dictionary = all_special[idx]
				var anim: AnimationPlayer = t["anim"]
				if anim.is_playing():
					var dur: float = maxf(0.001, anim.current_animation_length)
					active_entries.append([idx, float(anim.current_animation_position / dur)])
				else:
					active_mutable.erase(idx)
		_reply_sp.put_u16(active_entries.size())
		for e in active_entries:
			_reply_sp.put_u16(int(e[0]))
			_reply_sp.put_float(float(e[1]))

	var data := _reply_sp.data_array
	var hdr := PackedByteArray()
	hdr.resize(4)
	hdr.encode_u32(0, data.size())
	hdr.append_array(data)
	return hdr


func _ipc_loop() -> void:
	while true:
		var hdr := _read_exact(5)
		if hdr.size() < 5:
			get_tree().quit(0)
			return
		var cmd := hdr[0]
		var plen := hdr.decode_u32(1)
		var payload := _read_exact(plen)
		if payload.size() < plen:
			get_tree().quit(0)
			return

		if cmd == CMD_HELLO:
			var sp := StreamPeerBuffer.new()
			sp.big_endian = false
			sp.put_u16(_agents.size())
			sp.put_u16(_agents[0]["mutable_indices"].size() if _agents.size() > 0 else 0)
			_write_all(sp.data_array)

		elif cmd == CMD_RESET:
			var sp := StreamPeerBuffer.new()
			sp.big_endian = false
			sp.data_array = payload
			var cnt := sp.get_u16()
			for _k in range(cnt):
				var aid := sp.get_u16()
				if aid < _agents.size():
					_reset_agent(_agents[aid])
			var reply := _pack_step_reply()
			_write_all(reply)

		elif cmd == CMD_SNAPSHOT:
			var aid := payload.decode_u16(0)
			var blob := _build_snapshot_blob(_agents[aid])
			var out := PackedByteArray()
			out.resize(4)
			out.encode_u32(0, blob.size())
			out.append_array(blob)
			_write_all(out)

		elif cmd == CMD_RESTORE:
			var aid := payload.decode_u16(0)
			var blob := payload.slice(2)
			var ok := _restore_snapshot_blob(_agents[aid], blob)
			var ack := PackedByteArray([1 if ok else 0])
			_write_all(ack)

		elif cmd == CMD_STEP:
			var repeat: int = maxi(1, int(payload[0]))
			_repeat_rem = repeat
			_active_actions = payload.slice(1)
			for i in range(_agents.size()):
				var agent: Dictionary = _agents[i]
				var p: CharacterBody2D = agent["player"]
				if bool(agent["completed"]):
					p.tas_mask = 0
				else:
					p.tas_mask = int(_active_actions[i]) if i < _active_actions.size() else 0
				agent["just_completed"] = false
			_in_step_reply_pending = true
			return

		elif cmd == CMD_CLOSE:
			get_tree().quit(0)
			return


func _process(_delta: float) -> void:
	if not _in_step_reply_pending:
		return

	var any_early_done := false
	for agent in _agents:
		_flush_reconnects(agent)
		var p: CharacterBody2D = agent["player"]
		var ge: Area2D = agent["game_end"]
		var cur_frozen := bool(p.is_frozen)
		if cur_frozen and not bool(agent["was_frozen"]):
			agent["freeze_count"] = int(agent["freeze_count"]) + 1
		agent["was_frozen"] = cur_frozen

		var spd := p.velocity.length()
		if spd > float(agent["peak_speed"]):
			agent["peak_speed"] = spd

		if bool(ge.tas_completed) and not bool(agent["completed"]):
			agent["completed"] = true
			agent["just_completed"] = true
			any_early_done = true

		# Advance frame counter & update prev_mask after physics+process tick finishes
		agent["frame"] = int(agent["frame"]) + 1
		p.tas_prev_mask = p.tas_mask

	_repeat_rem -= 1
	if _repeat_rem > 0 and not any_early_done:
		# Keep same action held for remaining repeat ticks
		return

	_in_step_reply_pending = false
	var reply := _pack_step_reply()
	_write_all(reply)
	_ipc_loop()
