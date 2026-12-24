extends Node

# Optional human-run recorder (strictly for benchmark / ghost-race videos, NEVER used in training).
# Press F9 or finish the level (or close the window) to save an RLE JSON replay.

const LEVEL_SCENE_PATH := "res://scenes/level.tscn"

var _output_path: String = "user://human_replay.json"
var _rle: Array = []
var _cur_mask: int = -1
var _cur_cnt: int = 0
var _frame_idx: int = 0
var _saved: bool = false
var _completed: bool = false
var _level: Node
var _player: CharacterBody2D
var _game_end: Area2D
var _timer_lbl: Label
var _rec_lbl: Label


class _RecorderTick extends Node:
	var owner_rec: Node
	func _physics_process(_delta: float) -> void:
		owner_rec._record_tick()


func _ready() -> void:
	get_tree().set_meta("tas_disable_scene_change", true)
	Engine.physics_ticks_per_second = 60
	Engine.max_fps = 60
	Engine.time_scale = 1.0
	var args := OS.get_cmdline_user_args()
	var i := 0
	while i < args.size():
		if args[i] == "--out" and i + 1 < args.size():
			_output_path = args[i + 1]
			i += 2
		else:
			i += 1

	_level = load(LEVEL_SCENE_PATH).instantiate()
	add_child(_level)
	_level.get_node("SpecialTiles").update_internals()
	_player = _level.get_node("Player")
	_player.tas_use_virtual_input = false
	_game_end = _level.get_node("GameEnd")
	_timer_lbl = _level.get_node("Ui stuff/SpeedrunTimer")

	var layer := CanvasLayer.new()
	layer.layer = 10
	add_child(layer)
	_rec_lbl = Label.new()
	_rec_lbl.text = "REC • F9 to Save & Quit"
	_rec_lbl.position = Vector2(720, 12)
	_rec_lbl.add_theme_color_override("font_color", Color(1.0, 0.35, 0.35))
	layer.add_child(_rec_lbl)

	var tick := _RecorderTick.new()
	tick.process_priority = -100
	tick.process_physics_priority = -100
	tick.owner_rec = self
	add_child(tick)


func _unhandled_key_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and event.keycode == KEY_F9:
		_save_and_quit()


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST:
		_save_and_quit()


func _record_tick() -> void:
	if _saved:
		return
	var mask := 0
	if Input.is_action_pressed("left"):
		mask |= 1
	if Input.is_action_pressed("right"):
		mask |= 2
	if Input.is_action_pressed("jump"):
		mask |= 4

	if mask == _cur_mask:
		_cur_cnt += 1
	else:
		if _cur_cnt > 0:
			_rle.append([_cur_mask, _cur_cnt])
		_cur_mask = mask
		_cur_cnt = 1

	_frame_idx += 1
	_rec_lbl.text = "REC %.2fs (F:%d) • F9 Save" % [float(_frame_idx) / 60.0, _frame_idx]

	if bool(_game_end.tas_completed) and not _completed:
		_completed = true
		_save_and_quit()


func _save_and_quit() -> void:
	if _saved:
		return
	_saved = true
	if _cur_cnt > 0:
		_rle.append([_cur_mask, _cur_cnt])
	var payload := {
		"run_id": "human_" + str(int(Time.get_unix_time_from_system())),
		"source": "human",
		"label": "Human Run",
		"completed": _completed,
		"total_frames": _frame_idx,
		"frame0_seconds": float(_frame_idx) / 60.0,
		"ingame_timer_seconds": float(_timer_lbl.time),
		"inputs_rle": _rle,
		"tags": ["human"],
		"meta": {
			"note": "Recorded strictly for ghost-race benchmark comparison; never used in training.",
			"anomalies": [],
		},
	}
	var f := FileAccess.open(_output_path, FileAccess.WRITE)
	if f != null:
		f.store_string(JSON.stringify(payload, "\t"))
		f.close()
		print("Saved human replay to: ", _output_path)
	get_tree().quit(0)
