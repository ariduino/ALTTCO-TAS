extends CanvasLayer

# Toggleable AI/TAS HUD overlay rendered crisp at 1080p60 on top of gameplay.

var _font: Font
var _timer_lbl: Label
var _meta_lbl: Label
var _speed_lbl: Label
var _freeze_lbl: Label
var _freeze_bar: ColorRect
var _freeze_bar_bg: ColorRect
var _btn_left: Panel
var _btn_right: Panel
var _btn_jump: Panel
var _btn_left_lbl: Label
var _btn_right_lbl: Label
var _btn_jump_lbl: Label
var _badge_panel: PanelContainer
var _badge_lbl: Label
var _ghost_lbl: Label

var _run_label: String = "TAS RUN"
var _iter_text: String = ""
var _pb_delta_text: String = ""
var _ghost_count: int = 0
var _anomalies: Array = []
var _badge_timer: int = 0
var _last_anomaly_idx: int = -1

const COL_BG := Color(0.05, 0.08, 0.14, 0.78)
const COL_BORDER := Color(0.32, 0.65, 0.92, 0.85)
const COL_ACTIVE := Color(0.18, 0.82, 1.0, 0.95)
const COL_INACTIVE := Color(0.15, 0.20, 0.30, 0.75)
const COL_WARM := Color(0.98, 0.64, 0.22, 1.0)
const COL_FROZEN := Color(0.38, 0.84, 1.0, 1.0)
const COL_ALERT := Color(1.0, 0.28, 0.42, 0.92)


func setup(run_label: String, iter_text: String, pb_delta_text: String, anomalies: Array, ghost_count: int = 0) -> void:
	layer = 10
	_run_label = run_label
	_iter_text = iter_text
	_pb_delta_text = pb_delta_text
	_anomalies = anomalies
	_ghost_count = ghost_count
	_font = load("res://Tiny5/Tiny5-Regular.ttf")
	_build_ui()


func _make_panel_style(bg: Color, border: Color, bw: int = 2, radius: int = 6) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = bg
	sb.border_color = border
	sb.set_border_width_all(bw)
	sb.set_corner_radius_all(radius)
	sb.set_content_margin_all(8)
	return sb


func _make_label(text: String, size: int, color: Color = Color.WHITE) -> Label:
	var l := Label.new()
	l.text = text
	if _font != null:
		l.add_theme_font_override("font", _font)
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", color)
	return l


func _build_ui() -> void:
	# Top-right: Run Info, Timer, Frame Count
	var top_right := PanelContainer.new()
	top_right.add_theme_stylebox_override("panel", _make_panel_style(COL_BG, COL_BORDER))
	top_right.position = Vector2(675, 10)
	top_right.custom_minimum_size = Vector2(275, 0)
	add_child(top_right)

	var tr_box := VBoxContainer.new()
	tr_box.add_theme_constant_override("separation", 2)
	top_right.add_child(tr_box)

	var title_txt := _run_label
	if _iter_text != "":
		title_txt += "  •  " + _iter_text
	if _pb_delta_text != "":
		title_txt += "  (" + _pb_delta_text + ")"
	_meta_lbl = _make_label(title_txt, 14, Color(0.75, 0.90, 1.0))
	_meta_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	tr_box.add_child(_meta_lbl)

	_timer_lbl = _make_label("00.000s  |  F: 0000", 20, Color.WHITE)
	_timer_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	tr_box.add_child(_timer_lbl)

	if _ghost_count > 0:
		_ghost_lbl = _make_label("GHOSTS: %d" % _ghost_count, 13, Color(0.85, 0.72, 1.0))
		_ghost_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
		tr_box.add_child(_ghost_lbl)

	# Bottom-left: Input Display (◄ ► JUMP)
	var bot_left := PanelContainer.new()
	bot_left.add_theme_stylebox_override("panel", _make_panel_style(COL_BG, COL_BORDER))
	bot_left.position = Vector2(12, 474)
	add_child(bot_left)

	var in_row := HBoxContainer.new()
	in_row.add_theme_constant_override("separation", 6)
	bot_left.add_child(in_row)

	var left_pair := _make_key_pill("<", 42)
	_btn_left = left_pair[0]
	_btn_left_lbl = left_pair[1]
	in_row.add_child(_btn_left)

	var right_pair := _make_key_pill(">", 42)
	_btn_right = right_pair[0]
	_btn_right_lbl = right_pair[1]
	in_row.add_child(_btn_right)

	var jump_pair := _make_key_pill("JUMP", 84)
	_btn_jump = jump_pair[0]
	_btn_jump_lbl = jump_pair[1]
	in_row.add_child(_btn_jump)

	# Bottom-right: Speedometer + Freeze/Warmth bar
	var bot_right := PanelContainer.new()
	bot_right.add_theme_stylebox_override("panel", _make_panel_style(COL_BG, COL_BORDER))
	bot_right.position = Vector2(695, 456)
	bot_right.custom_minimum_size = Vector2(253, 0)
	add_child(bot_right)

	var br_box := VBoxContainer.new()
	br_box.add_theme_constant_override("separation", 4)
	bot_right.add_child(br_box)

	_speed_lbl = _make_label("SPD 000  (vx:0  vy:0)", 14, Color.WHITE)
	br_box.add_child(_speed_lbl)

	_freeze_lbl = _make_label("WARM: 15.0s", 13, COL_WARM)
	br_box.add_child(_freeze_lbl)

	var bar_holder := Control.new()
	bar_holder.custom_minimum_size = Vector2(232, 10)
	br_box.add_child(bar_holder)

	_freeze_bar_bg = ColorRect.new()
	_freeze_bar_bg.color = Color(0.12, 0.16, 0.24, 1.0)
	_freeze_bar_bg.size = Vector2(232, 10)
	bar_holder.add_child(_freeze_bar_bg)

	_freeze_bar = ColorRect.new()
	_freeze_bar.color = COL_WARM
	_freeze_bar.size = Vector2(232, 10)
	bar_holder.add_child(_freeze_bar)

	# Top-center: Anomaly / Glitch Callout Badge
	_badge_panel = PanelContainer.new()
	_badge_panel.add_theme_stylebox_override("panel", _make_panel_style(COL_ALERT, Color.WHITE, 2, 6))
	_badge_panel.position = Vector2(310, 12)
	_badge_panel.visible = false
	add_child(_badge_panel)

	_badge_lbl = _make_label("GLITCH DETECTED", 16, Color.WHITE)
	_badge_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_badge_panel.add_child(_badge_lbl)


func _make_key_pill(txt: String, w: float) -> Array:
	var p := Panel.new()
	p.custom_minimum_size = Vector2(w, 34)
	p.add_theme_stylebox_override("panel", _make_panel_style(COL_INACTIVE, Color(0.4, 0.5, 0.65, 0.6), 1, 4))
	var l := _make_label(txt, 16, Color(0.8, 0.85, 0.95))
	l.set_anchors_preset(Control.PRESET_FULL_RECT)
	l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	l.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	p.add_child(l)
	return [p, l]


func _set_pill(p: Panel, l: Label, active: bool, col: Color) -> void:
	if active:
		p.add_theme_stylebox_override("panel", _make_panel_style(col, Color.WHITE, 2, 4))
		l.add_theme_color_override("font_color", Color(0.03, 0.05, 0.1))
	else:
		p.add_theme_stylebox_override("panel", _make_panel_style(COL_INACTIVE, Color(0.4, 0.5, 0.65, 0.6), 1, 4))
		l.add_theme_color_override("font_color", Color(0.75, 0.82, 0.92))


func update_state(frame: int, mask: int, vx: float, vy: float, is_frozen: bool, ft_left: float, ft_stopped: bool) -> void:
	var secs := float(frame + 1) / 60.0
	_timer_lbl.text = "%06.3fs  |  F:%04d" % [secs, frame]

	var spd := Vector2(vx, vy).length()
	_speed_lbl.text = "SPD %03d  (vx:%+d  vy:%+d)" % [int(round(spd)), int(round(vx)), int(round(vy))]

	var col_l := Color(0.32, 0.88, 1.0)
	var col_j := Color(1.0, 0.82, 0.25)
	_set_pill(_btn_left, _btn_left_lbl, (mask & 1) != 0, col_l)
	_set_pill(_btn_right, _btn_right_lbl, (mask & 2) != 0, col_l)
	_set_pill(_btn_jump, _btn_jump_lbl, (mask & 4) != 0, col_j)

	if is_frozen:
		var frac: float = clamp(ft_left / 5.0, 0.0, 1.0)
		_freeze_bar.size.x = 232.0 * frac
		_freeze_bar.color = COL_FROZEN
		_freeze_lbl.text = "FROZEN: %.1fs" % ft_left
		_freeze_lbl.add_theme_color_override("font_color", COL_FROZEN)
	elif ft_stopped:
		_freeze_bar.size.x = 232.0
		_freeze_bar.color = Color(1.0, 0.50, 0.14)
		_freeze_lbl.text = "FIREPLACE: WARM"
		_freeze_lbl.add_theme_color_override("font_color", Color(1.0, 0.65, 0.25))
	else:
		var frac: float = clamp(ft_left / 15.0, 0.0, 1.0)
		_freeze_bar.size.x = 232.0 * frac
		_freeze_bar.color = COL_WARM
		_freeze_lbl.text = "WARM: %.1fs" % ft_left
		_freeze_lbl.add_theme_color_override("font_color", COL_WARM)

	# Anomaly callout badge
	for i in range(_anomalies.size()):
		if i == _last_anomaly_idx:
			continue
		var a: Dictionary = _anomalies[i]
		var af := int(a.get("frame", -999))
		if frame >= af and frame <= af + 2:
			var tag := str(a.get("tag", "ANOMALY")).replace("anomaly_", "").to_upper()
			var detail := str(a.get("detail", ""))
			_badge_lbl.text = "! %s: %s" % [tag, detail] if detail != "" else "! %s" % tag
			_badge_panel.visible = true
			_badge_timer = 150
			_last_anomaly_idx = i
			break

	if _badge_timer > 0:
		_badge_timer -= 1
		if _badge_timer == 0:
			_badge_panel.visible = false
