extends Node

# Single-player authentic replay verifier, Movie Maker renderer, and Ghost Swarm host.
# Drives the unmodified player via GLOBAL Input.action_press / action_release on
# exact 0->1 / 1->0 bit transitions (never touching virtual input hooks).

const LEVEL_SCENE_PATH := "res://scenes/level.tscn"
const HUD_SCRIPT_PATH := "res://tas/hud_overlay.gd"

var _replay_path: String = ""
var _ghosts_path: String = ""
var _trace_out: String = ""
var _show_hud: bool = true
var _label_override: String = ""
var _iter_override: String = ""
var _pb_delta_override: String = ""
var _extra_frames: int = 0
var _max_frames: int = 0
var _quit_on_end: bool = true
var _headless_verify: bool = false

var _actions: PackedByteArray = PackedByteArray()
var _prev_mask: int = 0
var _frame_idx: int = 0
var _completed: bool = false
var _completion_frame: int = -1
var _post_complete_left: int = 0
var _anomalies: Array = []

var _level: Node
var _player: CharacterBody2D
var _game_end: Area2D
var _timer_lbl: Label
var _hud: CanvasLayer = null

var _ghost_sprites: Array = []
var _ghost_traces: Array = []

var _trace_file: FileAccess = null
var _trace_rows: PackedStringArray = PackedStringArray()


class _InputDriver extends Node:
	var owner_harness: Node
	func _physics_process(_delta: float) -> void:
		owner_harness._apply_frame_input()


class _PostTickSampler extends Node:
	var owner_harness: Node
	func _process(_delta: float) -> void:
		owner_harness._sample_after_tick()


func _ready() -> void:
	get_tree().set_meta("tas_disable_scene_change", true)
	Engine.physics_ticks_per_second = 60
	_parse_args()

	if _headless_verify:
		var music := get_node_or_null("/root/Music")
		if music != null and music is AudioStreamPlayer:
			music.stop()
			music.autoplay = false

	_load_replay()

	if _trace_out != "":
		_trace_file = FileAccess.open(_trace_out, FileAccess.WRITE)

	_level = load(LEVEL_SCENE_PATH).instantiate()
	add_child(_level)

	var special_tiles: TileMapLayer = _level.get_node("SpecialTiles")
	special_tiles.update_internals()

	_player = _level.get_node("Player")
	_player.tas_use_virtual_input = false
	_game_end = _level.get_node("GameEnd")
	_timer_lbl = _level.get_node("Ui stuff/SpeedrunTimer")

	if _headless_verify:
		var wind := _level.get_node_or_null("Wind")
		if wind != null and wind is AudioStreamPlayer:
			wind.stop()
			wind.autoplay = false
		_silence_audio_recursive(_player)

	# Ensure clean starting Input state
	Input.action_release("left")
	Input.action_release("right")
	Input.action_release("jump")
	Input.action_release("pause")
	_prev_mask = 0

	# Load ghost traces if provided
	if _ghosts_path != "":
		_load_ghosts()

	# Toggleable AI/TAS HUD
	if _show_hud and not _headless_verify:
		var hud_script = load(HUD_SCRIPT_PATH)
		_hud = hud_script.new()
		var run_lbl := _label_override if _label_override != "" else "ALTTCO TAS"
		_hud.setup(run_lbl, _iter_override, _pb_delta_override, _anomalies, _ghost_sprites.size())
		add_child(_hud)

	# Driver runs BEFORE Player._physics_process is NOT needed if we dispatch
	# transitions in _process (at end of prior tick) so Godot 4's
	# pressed_physics_frame aligns get_axis() AND is_action_just_pressed()
	# on the exact same physics frame!
	# Apply frame 0 input right now inside _ready() before physics frame 1.
	_apply_frame_input()

	var sampler := _PostTickSampler.new()
	sampler.name = "PostTickSampler"
	sampler.process_priority = 1000
	sampler.owner_harness = self
	add_child(sampler)


func _silence_audio_recursive(node: Node) -> void:
	if node is AudioStreamPlayer:
		node.stop()
		node.autoplay = false
		node.volume_db = -80.0
	for c in node.get_children():
		_silence_audio_recursive(c)


func _parse_args() -> void:
	var args := OS.get_cmdline_user_args()
	var i := 0
	while i < args.size():
		var a := args[i]
		if a == "--replay" and i + 1 < args.size():
			_replay_path = args[i + 1]
			i += 2
		elif a == "--ghosts" and i + 1 < args.size():
			_ghosts_path = args[i + 1]
			i += 2
		elif a == "--trace-out" and i + 1 < args.size():
			_trace_out = args[i + 1]
			i += 2
		elif a == "--hud":
			_show_hud = true
			i += 1
		elif a == "--no-hud":
			_show_hud = false
			i += 1
		elif a == "--label" and i + 1 < args.size():
			_label_override = args[i + 1]
			i += 2
		elif a == "--iter" and i + 1 < args.size():
			_iter_override = args[i + 1]
			i += 2
		elif a == "--pb-delta" and i + 1 < args.size():
			_pb_delta_override = args[i + 1]
			i += 2
		elif a == "--extra-frames" and i + 1 < args.size():
			_extra_frames = max(0, int(args[i + 1]))
			i += 2
		elif a == "--max-frames" and i + 1 < args.size():
			_max_frames = max(0, int(args[i + 1]))
			i += 2
		elif a == "--quit-on-end":
			_quit_on_end = true
			i += 1
		elif a == "--no-quit":
			_quit_on_end = false
			i += 1
		elif a == "--headless-verify":
			_headless_verify = true
			i += 1
		else:
			i += 1


func _load_replay() -> void:
	if _replay_path == "":
		push_error("Missing --replay <path>")
		get_tree().quit(1)
		return
	var f := FileAccess.open(_replay_path, FileAccess.READ)
	if f == null:
		push_error("Cannot open replay: " + _replay_path)
		get_tree().quit(1)
		return
	var data = JSON.parse_string(f.get_as_text())
	f.close()
	if data == null or not (data is Dictionary):
		push_error("Invalid replay JSON: " + _replay_path)
		get_tree().quit(1)
		return

	var rle: Array = data.get("inputs_rle", [])
	var expanded := PackedByteArray()
	for pair in rle:
		var m := int(pair[0])
		var cnt := int(pair[1])
		var start := expanded.size()
		expanded.resize(start + cnt)
		for j in range(cnt):
			expanded[start + j] = m
	_actions = expanded

	if _label_override == "":
		_label_override = str(data.get("label", data.get("run_id", "ALTTCO TAS")))
	if _iter_override == "" and data.has("iteration"):
		_iter_override = "IT " + str(data["iteration"])
	var meta: Dictionary = data.get("meta", {})
	_anomalies = meta.get("anomalies", data.get("anomalies", []))


func _load_ghosts() -> void:
	var f := FileAccess.open(_ghosts_path, FileAccess.READ)
	if f == null:
		return
	var manifest = JSON.parse_string(f.get_as_text())
	f.close()
	if manifest == null or not (manifest is Array):
		return

	var base_sprite: AnimatedSprite2D = _player.get_node("AnimatedSprite2D")
	var frames_res := base_sprite.sprite_frames
	var ghost_layer := Node2D.new()
	ghost_layer.name = "GhostLayer"
	ghost_layer.z_index = -1
	_level.add_child(ghost_layer)

	for g in manifest:
		var trace: Array = g.get("trace", [])
		if trace.size() == 0:
			continue
		var c_arr: Array = g.get("color", [0.4, 0.85, 1.0, 0.42])
		var sp := AnimatedSprite2D.new()
		sp.sprite_frames = frames_res
		sp.offset = Vector2(-0.5, -2)
		sp.modulate = Color(float(c_arr[0]), float(c_arr[1]), float(c_arr[2]), float(c_arr[3]))
		sp.play("idle")
		ghost_layer.add_child(sp)
		_ghost_sprites.append(sp)
		_ghost_traces.append(trace)


func _apply_frame_input() -> void:
	var mask := 0
	if _frame_idx < _actions.size() and not _completed:
		mask = int(_actions[_frame_idx])
	_set_action_diff("left", 1, mask)
	_set_action_diff("right", 2, mask)
	_set_action_diff("jump", 4, mask)
	_prev_mask = mask


func _set_action_diff(action: String, bit: int, new_mask: int) -> void:
	var was := (_prev_mask & bit) != 0
	var now := (new_mask & bit) != 0
	if now and not was:
		Input.action_press(action)
	elif not now and was:
		Input.action_release(action)


func _sample_after_tick() -> void:
	var ft: Timer = _player.get_node("FreezeTimer")
	var ft_stopped := ft.is_stopped()
	var ft_left := 0.0 if ft_stopped else float(ft.time_left)
	var just_done := bool(_game_end.tas_completed) and not _completed
	if just_done:
		_completed = true
		_completion_frame = _frame_idx
		_post_complete_left = _extra_frames

	if _trace_file != null:
		var line := "%d,%.9f,%.9f,%.9f,%.9f,%d,%d,%.9f,%.9f,%d,%d" % [
			_frame_idx,
			_player.position.x,
			_player.position.y,
			_player.velocity.x,
			_player.velocity.y,
			1 if _player.is_frozen else 0,
			1 if ft_stopped else 0,
			ft_left,
			float(_timer_lbl.time),
			1 if _completed else 0,
			_prev_mask,
		]
		_trace_file.store_line(line)

	if _hud != null:
		_hud.update_state(_frame_idx, _prev_mask, _player.velocity.x, _player.velocity.y, _player.is_frozen, ft_left, ft_stopped)

	# Update ghosts
	for i in range(_ghost_sprites.size()):
		var tr: Array = _ghost_traces[i]
		var idx: int = mini(_frame_idx, tr.size() - 1)
		var pt: Array = tr[idx]
		var sp: AnimatedSprite2D = _ghost_sprites[i]
		sp.position = Vector2(float(pt[0]), float(pt[1]))
		if pt.size() >= 3:
			sp.flip_h = int(pt[2]) < 0
		if pt.size() >= 4:
			var g_frozen := int(pt[3]) != 0
			var anim_name := "freeze" if g_frozen else "idle"
			if sp.animation != anim_name:
				sp.play(anim_name)

	_frame_idx += 1

	var hit_max := (_max_frames > 0 and _frame_idx >= _max_frames)
	var hit_actions_end := (_frame_idx >= _actions.size())
	var hit_complete_end := (_completed and _post_complete_left <= 0)
	if _completed and _post_complete_left > 0:
		_post_complete_left -= 1

	if _quit_on_end and (hit_max or hit_actions_end or hit_complete_end):
		if _trace_file != null:
			_trace_file.flush()
			_trace_file.close()
			_trace_file = null
		Input.action_release("left")
		Input.action_release("right")
		Input.action_release("jump")
		get_tree().quit(0)
		return

	# Queue input transitions for the UPCOMING physics tick so both
	# is_action_pressed() / get_axis() and is_action_just_pressed()/released()
	# fire on the exact same frame as train_harness.gd.
	_apply_frame_input()
