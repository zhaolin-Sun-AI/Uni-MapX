"""Skill capabilities and use notes. Signatures are taken from the live methods."""

# Explicit capabilities. No simulator, network, session, or bridge objects cross this boundary.
QUERIES = set(
    """
    help aperture_fit fit_check object_progress demo_rotations latest_obs check_change pinch_evidence jaw_closure_check held_object bind_payload robot_state_summary
    get_tcp_pose get_rgb locate detect_table_foreground get_mask align_planar_masks
    views camera geometry_view preview load_crop show_image update_scene get_pointcloud
    check_obstacle_clearance solve_pick_and_orient solve_pose triangulate_feature
    plan measure_held_tip budget_status last_pick_result last_anomaly
""".split()
)
ACTIONS = set(
    """
    execute_plan grasp open_gripper close_gripper inspect_close sweep_views move_to follow_path
    bimanual_follow bimanual_move handover pick place align_held_feature
    probe_tool_contact_z brace_receptacle insert press push_or_sweep strike pour_tilt
    pivot_held turn_wrist turn_regrasp wait_quiescent wait_for_scene_event finish
""".split()
)
PLAN_EDITS = {"set_plan", "update_plan", "record_visual_residual"}


FULL_REFERENCE = {
    "get_tcp_pose": "Returns tcp_m, q, pitch_down_deg, yaw_deg, roll_deg, grip_obs, grip_cmd, jaw_mm.",
    "grasp": "Supply measured solid vertices in world coordinates. For a side grip include both faces. Confirm the future signed orientation with direction and final_pyr. Preview with ctrl.plan after positioning the hand. Live use closes gradually at the actual pose and stops for observation before lifting. Pad overlap is geometric, never proof of force closure.",
    "plan": "Pass a nonempty list of dicts with skill and named arguments. Each stage starts at the previous virtual state. On failure read failed_index (zero-based), reason and optional first_conflict from the top-level report. stages excludes the failed action and can be empty. estimated_steps counts the successful prefix only. Use include_paths=True for joint samples.",
    "pick": "The target is the pad centre. The approach_dir points from hover to target. pre_open_gap_mm is the commanded opening. expected_gap_mm is a prediction of the grasped width. Check motion, settled gap and wrist appearance separately. An occupied hand must be released explicitly before another pick.",
    "place": "release=False stays at the target unless retract_while_holding=True. release_verified means the jaws opened. placement_verified is unknown until observed. Excessive contact error keeps the grip. Verify support before continuing.",
    "move_to": "A guard monitors tracking error and caps ramped moves at approach speed. Guarded and strike moves skip scene and track checks by default. Set use_scene_cloud_obstacles and avoid_tracked_objects explicitly to check the approach. Use transit for free travel, loaded for rigid carries, open_container for gentle carries, approach for controlled contact, spiral for fine descent and strike for a brief impact without a speed ramp. Free motion checks sensed geometry. route_over_scene=False disables automatic routing and the default scene checks. Request use_scene_cloud_obstacles=True to check a direct path. A joint fallback is disclosed. Forbid it with cartesian=True. include_path=True returns the nominal joint commands in a preview.",
    "strike": "This live skill approaches, strikes and rebounds. A successful rebound can leave contact_detected unknown. Verify the effect separately. For an impact segment with your own recovery, preview move_to with speed='strike' and dry_run=True.",
    "open_gripper": "Direct gripper commands require an action program. Preview one empty hand with ctrl.plan([dict(skill='open_gripper', arm=arm, target_gap_mm=gap_mm)]). This predicts opening and cost without checking the finger sweep.",
    "locate": "Cam names are cam_head, cam_left_wrist, cam_right_wrist. Use cam='auto' or step='best' with focus_xyz. Use a fixed camera and frame with pixel prompts. Historical detections never write live tracks. Check measured_step, ray_plane_fallback, depth_source and sigma_xyz_mm.",
    "get_mask": "An explicit historical step segments the saved frame and leaves current tracks unchanged. A missing capture raises. An empty detection returns an all-false array.",
    "get_pointcloud": "Check source (fused_stereo, silhouette_hull or none) and per-point last_step, frame_count and sigma_mm alongside pts_world_m and rgb. Treat missing coverage as unknown. top_rim_circle_xy_r_m is an optional top-slice fit. Check top_rim_arc_coverage_deg, top_rim_fit_rms_mm and images before using it.",
    "solve_pose": "Use pitch_tol_deg here. allow_pitch_relax belongs to motion calls. Candidate pitches are clipped to [-45, 88] degrees. Set antipodal_yaw=False to disable the default half-turn alternative. roll_candidates defaults to (0.0,) and takes precedence over roll_deg. Check returned angles and preview travel separately.",
    "measure_held_tip": "Check views_used, parallax and ray errors. A lone estimate may only be a prior. Triangulate a distinctive physical feature if silhouettes disagree.",
    "solve_pick_and_orient": "Returns a ranked SolutionSet with best and solutions. The reference point body_ref_init_xyz, not necessarily the TCP, is mapped to target_xyz. Specify signed primary and secondary directions for a unique rotation. Independently check the full transfer with plan.",
    "insert": "The target is the mouth, the axis points inward and tool_offset_local_m is expressed in the gripper frame. The preview covers approach and nominal axial motion. The seated flag measures estimated tip travel assuming a rigid grasp. Recheck the live object. Without credible seating the gripper stays closed.",
    "handover": "Verify graspable material at the proposed receiver point. Geometry cannot establish capture or resistance to rotation. Re-measure the payload after transfer.",
    "bimanual_move": "Accepts a pose or list for either arm. Same checks as bimanual_follow. Gripper commands take effect before travel. Use flexible_timing only when independent arm timing is acceptable.",
    "pivot_held": "Rotate about the world axis through the offset point. Positive angles follow the right-hand rule. The offset is expressed in the gripper frame in metres.",
    "budget_status": "Reports sim_step, motion_turn_steps, demo_pace_mean and reserved_finish_steps. Remaining time is unknown. Legacy est_usable_left is None.",
    "finish": "Choose open_and_home, open_only, or hold_in_place to match the instruction. Inspect the resulting scene before concluding.",
}
