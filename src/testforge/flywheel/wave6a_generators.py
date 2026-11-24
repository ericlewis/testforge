"""Deterministic Wave 6A real-data + synthetic generators for train/serve alignment and gap closure."""
from __future__ import annotations

import json
import random
import re
from typing import Any, Mapping, Sequence

COLS = ("id", "source_family", "source", "workflow", "state", "questions", "gold")


def _row(
    rid: str,
    *,
    source_family: str,
    source: str,
    workflow: str,
    state_obj: Any,
    questions: dict[str, Any],
    gold: dict[str, Any],
) -> dict[str, str]:
    st_str = state_obj if isinstance(state_obj, str) else json.dumps(state_obj, ensure_ascii=False)
    return {
        "id": rid,
        "source_family": source_family,
        "source": source,
        "workflow": workflow,
        "state": st_str,
        "questions": json.dumps(questions, ensure_ascii=False),
        "gold": json.dumps(gold, ensure_ascii=False),
    }


def _choice_gold(criteria_keys: Sequence[str], winner: str) -> dict[str, Any]:
    return {
        "type": "choice",
        "choice": winner,
        "probabilities": {str(k): (1.0 if str(k) == str(winner) else 0.0) for k in criteria_keys},
    }


def _noul_gold(is_true: bool) -> dict[str, Any]:
    v = 1.0 if is_true else 0.0
    return {
        "type": "noul",
        "noul": v,
        "probabilities": {"false": 1.0 - v, "true": v},
    }


def _parse_json(val: Any) -> Any:
    return json.loads(val) if isinstance(val, str) else val


# ---------------------------------------------------------------------------
# 1. Counterfactual 4-way reply-selection routing + balanced should_call noul
# ---------------------------------------------------------------------------

_W6A_ROUTING_DOMAINS: tuple[dict[str, Any], ...] = (
    {
        "domain": "observatory_telescope_ctrl",
        "tool": "slew_optical_mount",
        "desc": "Slew an equatorial telescope mount to sky coordinates and start tracking.",
        "req": [("mount_id", "string", "Telescope mount identifier", ("MNT-SUBARU-1", "MNT-KECK-2", "MNT-ALMA-4", "MNT-VLT-3")),
                ("target_ra", "string", "Right ascension HH:MM:SS", ("05:34:31", "12:30:49", "19:50:47", "00:42:44")),
                ("filter_band", "string", "Optical filter code", ("H-alpha", "O-III", "r-band", "g-band"))],
        "opt": ("exposure_sec", "300", "Exposure duration in seconds"),
        "siblings": ["read_dome_humidity", "calibrate_guider_cam", "park_mirror_cover", "log_seeing_fwhm"],
        "direct": "Our optical mount slew targets use standard J2000 equatorial coordinates and standard narrowband/broadband filters.",
    },
    {
        "domain": "coldchain_vaccine_depot",
        "tool": "dispatch_cryo_shipper",
        "desc": "Dispatch an ultra-low thermal shipper from a cold-chain depot.",
        "req": [("depot_code", "string", "Origin depot code", ("DEP-ZRH-02", "DEP-OSL-01", "DEP-SGP-05", "DEP-YYZ-03")),
                ("lot_serial", "string", "Cryo lot serial identifier", ("LOT-8841B", "LOT-4429M", "LOT-9102K", "LOT-6730P")),
                ("setpoint_c", "integer", "Target chamber temperature Celsius", ("-70", "-80", "-20", "-65"))],
        "opt": ("courier_tier", "priority_air", "Cold-chain transport tier"),
        "siblings": ["inspect_dry_ice_mass", "ack_thermal_excursion", "print_gdp_manifest", "lock_freezer_vault"],
        "direct": "Dry-ice ultra-low shippers hold -70 C for up to 96 hours before re-icing is required per depot SOP.",
    },
    {
        "domain": "rail_interlocking_signal",
        "tool": "set_junction_aspect",
        "desc": "Command an interlocking signal aspect after route locking completes.",
        "req": [("signal_post", "string", "Trackside signal identifier", ("SIG-N412", "SIG-S108", "SIG-E225", "SIG-W309")),
                ("route_code", "string", "Locked interlocking route ID", ("RT-NORTH-B", "RT-YARD-04", "RT-BYPASS-2", "RT-LOOP-7")),
                ("aspect_state", "string", "Signal aspect command", ("proceed_caution", "clear_main", "restrict_shunt", "approach_slow"))],
        "opt": ("timer_sec", "45", "Route hold release timeout"),
        "siblings": ["poll_axle_counter", "clamp_switch_point", "clear_track_occupancy", "broadcast_cab_bulletin"],
        "direct": "Interlocking aspects can only clear after downstream axle counters report an unoccupied track circuit.",
    },
    {
        "domain": "geothermal_wellhead_ops",
        "tool": "throttle_brine_valve",
        "desc": "Adjust wellhead reinjection choke valve aperture on a geothermal loop.",
        "req": [("well_id", "string", "Geothermal wellhead ID", ("GW-REYK-04", "GW-TAUPO-11", "GW-LARD-07", "GW-SALTON-2")),
                ("aperture_pct", "integer", "Choke valve opening percent", ("35", "50", "65", "80")),
                ("loop_circuit", "string", "Production or reinjection loop", ("reinjection_west", "production_east", "flash_binary", "makeup_north"))],
        "opt": ("ramp_rate", "2pct_min", "Valve travel ramp speed"),
        "siblings": ["sample_silica_scale", "vent_noncondensable_gas", "check_casing_pressure", "log_turbine_enthalpy"],
        "direct": "Reinjection loop balancing limits aperture ramps to avoid casing pressure transients during steam separation.",
    },
    {
        "domain": "biotech_fermenter_batch",
        "tool": "adjust_sparger_airflow",
        "desc": "Set dissolved-oxygen sparger airflow rate for a bioreactor batch.",
        "req": [("vessel_id", "string", "Bioreactor vessel tag", ("BRX-500L-A", "BRX-2000L-C", "BRX-100L-D", "BRX-1000L-B")),
                ("batch_code", "string", "Active fermentation batch code", ("BF-2026-814", "BF-2026-309", "BF-2026-522", "BF-2026-147")),
                ("airflow_slpm", "integer", "Standard liters per minute", ("120", "185", "240", "95"))],
        "opt": ("antifoam_pulse", "auto", "Automated antifoam dosing mode"),
        "siblings": ["sample_optical_density", "calibrate_ph_probe", "harvest_supernatant", "autoclave_drain_line"],
        "direct": "Bioreactor DO cascades pair sparger SLPM with agitation RPM to avoid shear stress on mammalian cultures.",
    },
    {
        "domain": "port_crane_berth_plan",
        "tool": "assign_gantry_crane",
        "desc": "Assign a ship-to-shore gantry crane to a berthed container bay.",
        "req": [("crane_id", "string", "Gantry crane identifier", ("STS-07", "STS-12", "STS-03", "STS-19")),
                ("vessel_imo", "string", "Vessel IMO registry code", ("IMO-9321481", "IMO-9482710", "IMO-9610294", "IMO-9174823")),
                ("bay_number", "integer", "Target container stowage bay", ("14", "22", "38", "06"))],
        "opt": ("spreader_mode", "twin_20ft", "Spreader twistlock configuration"),
        "siblings": ["book_straddle_carrier", "verify_reefer_plugs", "record_draft_marks", "release_mooring_gang"],
        "direct": "Ship-to-shore crane allocations require bay clearances matching hatch cover weight and outreach envelope.",
    },
    {
        "domain": "museum_conservation_hvac",
        "tool": "tune_gallery_desiccant",
        "desc": "Adjust relative humidity setpoint for an archival conservation gallery.",
        "req": [("gallery_wing", "string", "Archival room identifier", ("WING-TEXTILE-3", "WING-PARCHMENT-1", "WING-OIL-5", "WING-LACQUER-2")),
                ("target_rh_pct", "integer", "Relative humidity target percent", ("45", "50", "42", "48")),
                ("air_changes_hr", "number", "Filtration air changes per hour", ("2.5", "3.0", "1.8", "4.0"))],
        "opt": ("uv_louver_angle", "15deg", "Skylight louver angle"),
        "siblings": ["read_psychrometer_log", "replace_hepa_cassette", "check_pest_traps", "seal_vitrines"],
        "direct": "Archival conservation standards hold parchment and oil canvas wings near 45-50% RH with slow drift rates.",
    },
    {
        "domain": "subsea_rov_inspection",
        "tool": "deploy_tether_winch",
        "desc": "Pay out umbilical tether cable for a subsea ROV inspection dive.",
        "req": [("rov_unit", "string", "Subsea ROV hull identifier", ("ROV-TRITON-4", "ROV-NEREUS-2", "ROV-JASON-9", "ROV-KAIMA-5")),
                ("target_depth_m", "integer", "Operating depth in meters", ("420", "850", "1250", "310")),
                ("cathodic_probe", "string", "Contact probe mount mode", ("extended_tip", "retracted_sonar", "dual_laser", "torque_tool"))],
        "opt": ("tether_slack_m", "18", "Free catenary tether slack"),
        "siblings": ["ping_usbl_transponder", "flush_thruster_pod", "capture_multibeam_swath", "log_anode_potential"],
        "direct": "Umbilical pay-out tracks vessel DP excursion plus vertical depth before activating manipulator hydraulics.",
    },
    {
        "domain": "forestry_lidar_cruise",
        "tool": "queue_canopy_transect",
        "desc": "Schedule an airborne LiDAR transect pass over a timber stand.",
        "req": [("stand_id", "string", "Forest compartment code", ("COMP-CEDAR-41", "COMP-FIR-18", "COMP-PINE-73", "COMP-SPRUCE-09")),
                ("altitude_agl_m", "integer", "Flight height above ground meters", ("350", "500", "280", "450")),
                ("pulse_rate_khz", "integer", "Laser pulse frequency kHz", ("200", "300", "400", "150"))],
        "opt": ("scan_angle_deg", "20", "Half-scan swath angle"),
        "siblings": ["download_imu_trajectory", "calibrate_gnss_base", "mask_cloud_shadow", "export_chm_raster"],
        "direct": "Leaf-on canopy cruising typically uses 200-400 kHz pulse density with at least 40% sidelap between lines.",
    },
    {
        "domain": "aquaculture_cage_feeding",
        "tool": "trigger_pneumatic_blower",
        "desc": "Run feed blower delivery to a marine net-pen cage.",
        "req": [("pen_code", "string", "Offshore cage identifier", ("PEN-FJORD-06", "PEN-COVE-12", "PEN-SOUND-03", "PEN-BAY-09")),
                ("pellet_grade_mm", "string", "Feed pellet diameter", ("6mm_grower", "9mm_finisher", "4mm_smolt", "12mm_brood")),
                ("dose_kg", "integer", "Batch feed mass kilograms", ("140", "220", "95", "310"))],
        "opt": ("current_offset", "upstream_2m", "Spreader drift compensation"),
        "siblings": ["check_sea_lice_cam", "raise_oxygen_diffuser", "clean_foul_mesh", "log_water_salinity"],
        "direct": "Feed blowers pause automatically if subsea waste-pellet cameras detect uneaten sinking kernels.",
    },
    {
        "domain": "windturbine_pitch_maint",
        "tool": "feather_rotor_blades",
        "desc": "Command hydraulic blade pitch to feather position for maintenance.",
        "req": [("turbine_tag", "string", "Wind turbine identifier", ("WTG-NORTH-14", "WTG-RIDGE-03", "WTG-SHOAL-27", "WTG-MESA-08")),
                ("pitch_deg", "integer", "Target blade feather angle", ("88", "90", "85", "82")),
                ("lock_pin", "string", "Rotor mechanical lock state", ("engaged_top_dead", "engaged_mid", "service_brake_only", "yaw_clamped"))],
        "opt": ("yaw_heading_deg", "245", "Nacelle upwind heading"),
        "siblings": ["inspect_gearbox_chip", "measure_tower_sway", "test_pitch_accumulator", "reset_slipring_fault"],
        "direct": "Rotor feathering requires nacelle anemometers below maintenance wind speed cutoff before engaging the lock pin.",
    },
    {
        "domain": "tunnel_tbm_boring",
        "tool": "balance_slurry_pressure",
        "desc": "Set excavation face bentonite slurry support pressure on a TBM.",
        "req": [("tbm_drive", "string", "Tunnel boring drive code", ("TBM-RIVER-E", "TBM-CROSS-W", "TBM-METRO-N2", "TBM-HYDRO-S1")),
                ("face_bar", "number", "Target chamber pressure in bar", ("2.4", "3.1", "1.8", "2.9")),
                ("ring_seq", "integer", "Precast liner ring number", ("412", "785", "190", "604"))],
        "opt": ("foam_injection_lpm", "35", "Bentonite conditioning rate"),
        "siblings": ["erect_segment_key", "grout_tail_annulus", "survey_laser_guidance", "drain_muck_skip"],
        "direct": "Slurry shield pressure offsets groundwater hydrostatic head plus overburden cover across mixed rock faces.",
    },
    {
        "domain": "printshop_offset_press",
        "tool": "set_ink_key_profile",
        "desc": "Load CIP3 ink-zone opening profile across sheetfed offset units.",
        "req": [("press_id", "string", "Offset printing press unit", ("PRESS-XL106-A", "PRESS-SM74-B", "PRESS-ROLAND-2", "PRESS-KOMORI-4")),
                ("job_ticket", "string", "Prepress plate imposition ticket", ("JOB-MAG-4412", "JOB-CAT-8801", "JOB-ART-2190", "JOB-PKG-5534")),
                ("stock_gsm", "integer", "Paper sheet weight GSM", ("135", "170", "90", "250"))],
        "opt": ("fountain_temp_c", "10.5", "Dampening chiller setpoint"),
        "siblings": ["scan_color_bar_dens", "wash_blanket_cylinder", "check_sheet_register", "coat_aqueous_gloss"],
        "direct": "CIP3 ink presets scale sweep density curves by coated vs. uncoated stock ink-absorption gain.",
    },
    {
        "domain": "botanical_seedbank_vault",
        "tool": "seal_germplasm_drawer",
        "desc": "Assign and lock an accession drawer inside a seed germplasm vault.",
        "req": [("accession_id", "string", "Germplasm accession catalog ID", ("ACC-BARLEY-902", "ACC-MILLET-415", "ACC-TEFF-118", "ACC-LUPIN-673")),
                ("vault_bay", "string", "Cryo/cold vault bay code", ("BAY-MINUS20-C", "BAY-CRYO-N2", "BAY-DRY-04", "BAY-BACKUP-B")),
                ("moisture_pct", "number", "Equilibrium seed moisture %", ("5.2", "4.8", "6.1", "5.5"))],
        "opt": ("foil_pouch_seal", "tri_laminate", "Barrier pouch material"),
        "siblings": ["run_germination_test", "log_silica_desiccant", "audit_barcode_tray", "print_passport_label"],
        "direct": "Orthodox crop accessions dry to roughly 5% equilibrium moisture before triple-layer foil pouch sealing.",
    },
    {
        "domain": "hydroponic_nutrient_mix",
        "tool": "dose_stock_concentrate",
        "desc": "Inject Part A/B macro-nutrient stock into a recirculating reservoir.",
        "req": [("zone_bay", "string", "Greenhouse NFT zone ID", ("ZONE-BASIL-02", "ZONE-TOMATO-07", "ZONE-LETTUCE-11", "ZONE-PEPPER-05")),
                ("target_ec_ms", "number", "Electrical conductivity mS/cm", ("1.8", "2.4", "1.5", "2.1")),
                ("target_ph", "number", "Reservoir acidity pH setpoint", ("5.8", "6.0", "5.6", "6.2"))],
        "opt": ("water_temp_c", "19.5", "Chiller loop temperature"),
        "siblings": ["flush_drip_emitters", "check_uv_sterilizer", "read_par_canopy", "balance_nitric_acid"],
        "direct": "Part A calcium nitrate and Part B sulfates are injected separately into mixing headers to prevent precipitation.",
    },
    {
        "domain": "ski_patrol_avalanche_ctrl",
        "tool": "arm_gas_exploder_mast",
        "desc": "Arm a remote ridge avalanche gas exploder before dawn control.",
        "req": [("sector_bowl", "string", "Alpine slide path sector", ("BOWL-COULOIR-3", "BOWL-CORNICE-7", "BOWL-CHUTE-12", "BOWL-SADDLE-5")),
                ("mast_unit", "string", "Remote gas exploder tower ID", ("GAZ-M04", "GAZ-M11", "GAZ-M09", "GAZ-M02")),
                ("mix_ratio", "string", "Oxygen/propane charge mix", ("standard_full", "heavy_storm", "reduced_spring", "test_purge"))],
        "opt": ("closure_sweep_id", "SWP-0530", "Patrol sweep clearance tag"),
        "siblings": ["poll_ridge_anemometer", "log_crown_fracture", "check_beacon_gate", "update_runout_closure"],
        "direct": "Remote gas exploder firing requires confirmed patrol sweep clearance of every runout zone beneath the bowl.",
    },
    {
        "domain": "radio_spectrum_licensing",
        "tool": "allocate_microwave_link",
        "desc": "Assign a point-to-point licensed microwave frequency channel pair.",
        "req": [("callsign_pair", "string", "Tx/Rx station callsign pair", ("WL-412/WL-419", "WL-805/WL-811", "WL-229/WL-234", "WL-618/WL-621")),
                ("band_ghz", "string", "Frequency band identifier", ("11GHz", "18GHz", "23GHz", "6GHz_lower")),
                ("bandwidth_mhz", "integer", "Channel width in MHz", ("40", "80", "28", "56"))],
        "opt": ("polarization", "dual_xp", "Antenna polarization mode"),
        "siblings": ["run_path_fade_study", "check_rain_zone_avail", "query_fcc_coordination", "emit_antenna_tilt"],
        "direct": "High-band microwave links account for regional rain-fade margin and co-channel interference contours.",
    },
    {
        "domain": "recycling_optical_sort",
        "tool": "tune_nir_air_jet",
        "desc": "Update NIR polymer ejector pulse window on a material recovery belt.",
        "req": [("sorter_line", "string", "Optical sorter conveyor line", ("MRF-PET-L1", "MRF-HDPE-L2", "MRF-PP-L3", "MRF-ALU-L4")),
                ("resin_grade", "string", "Target polymer classification", ("PET_clear", "HDPE_natural", "PP_rigid", "LDPE_film")),
                ("pulse_ms", "integer", "Pneumatic jet duration ms", ("14", "18", "11", "22"))],
        "opt": ("belt_speed_mps", "2.8", "Infeed belt velocity"),
        "siblings": ["clean_halogen_emitter", "weigh_bale_output", "reject_black_carbon", "sample_purity_grab"],
        "direct": "Near-infrared sorters require clean air-knife optics and consistent monolayer belt speed for sharp ejections.",
    },
    {
        "domain": "bridge_strain_monitoring",
        "tool": "zero_fbg_interrogator",
        "desc": "Re-zero fiber Bragg grating strain channels after dead-load trim.",
        "req": [("span_id", "string", "Bridge span structure ID", ("SPAN-ARCH-MAIN", "SPAN-APPROACH-W", "SPAN-TOWER-N", "SPAN-VIADUCT-E")),
                ("channel_bank", "string", "Optical interrogator bank", ("FBG-BANK-A", "FBG-BANK-B", "FBG-BANK-C", "FBG-BANK-D")),
                ("temp_comp_c", "number", "Deck reference temperature C", ("14.2", "21.8", "6.5", "18.0"))],
        "opt": ("sample_hz", "100", "Optical sweep rate Hz"),
        "siblings": ["compute_modal_freq", "flag_expansion_joint", "correlate_wim_axle", "export_tiltmeter_csv"],
        "direct": "Fiber Bragg grating zeroing must apply thermal apparent-strain compensation matched to structural steel.",
    },
    {
        "domain": "cargo_drone_corridor",
        "tool": "file_bvlos_corridor",
        "desc": "Activate a BVLOS cargo UAS flight slot along an approved corridor.",
        "req": [("tail_number", "string", "Unmanned aircraft tail ID", ("UAS-904C", "UAS-712M", "UAS-338K", "UAS-551R")),
                ("corridor_id", "string", "Published UTM corridor ID", ("UTM-VALLEY-02", "UTM-COAST-05", "UTM-RIVER-01", "UTM-HARBOR-04")),
                ("cruise_ft_msl", "integer", "Assigned cruise altitude ft", ("380", "450", "320", "410"))],
        "opt": ("payload_kg", "18", "Cargo pod gross mass"),
        "siblings": ["check_notam_tfr", "verify_c2_lte_link", "inspect_battery_soh", "reserve_vertiport_pad"],
        "direct": "BVLOS UTM slots validate C2 cellular/satcom redundancy plus 4D strategic deconfliction along corridor legs.",
    },
    {
        "domain": "desalination_ro_membrane",
        "tool": "trigger_cip_membrane_flush",
        "desc": "Start clean-in-place chemical permeate flush on an SWRO rack.",
        "req": [("rack_unit", "string", "Reverse osmosis pressure rack", ("SWRO-RACK-03", "SWRO-RACK-08", "SWRO-RACK-01", "SWRO-RACK-06")),
                ("reagent_mix", "string", "CIP chemical wash formula", ("citric_low_ph", "caustic_biofilm", "edta_sulfate", "permeate_rinse")),
                ("soak_min", "integer", "Recirculation soak minutes", ("45", "60", "30", "90"))],
        "opt": ("crossflow_m3h", "24", "Clean pump recirculation rate"),
        "siblings": ["measure_differential_dp", "dose_antiscalant", "check_silt_density", "blend_calcite_post"],
        "direct": "Low-pH citric CIP targets inorganic carbonate scaling whereas high-pH caustic washes strip organic biofilm.",
    },
    {
        "domain": "university_lab_cryogenics",
        "tool": "topoff_helium_dewar",
        "desc": "Transfer liquid helium top-off to an NMR superconducting magnet.",
        "req": [("magnet_bay", "string", "Spectrometer cryostat bay", ("NMR-800MHZ-2", "NMR-600MHZ-1", "NMR-950MHZ-4", "NMR-500MHZ-3")),
                ("dewar_serial", "string", "Supply helium transport dewar", ("LHE-DEW-19", "LHE-DEW-07", "LHE-DEW-24", "LHE-DEW-12")),
                ("target_level_pct", "integer", "Cryostat target fill %", ("85", "90", "80", "88"))],
        "opt": ("recovery_line", "open_manifold", "Helium gas recovery return valve"),
        "siblings": ["monitor_nitrogen_jacket", "check_boiloff_flow", "shim_supercon_coils", "log_quench_vent"],
        "direct": "Helium top-offs pre-cool transfer stingers and connect boil-off recovery manifolds before opening supply pressure.",
    },
    {
        "domain": "freight_yard_loco_assign",
        "tool": "couple_switcher_consist",
        "desc": "Assign yard switcher locomotive power to an outbound freight consist.",
        "req": [("loco_unit", "string", "Switcher locomotive number", ("LOCO-GP38-204", "LOCO-MP15-118", "LOCO-SD40-312", "LOCO-SW15-089")),
                ("bowl_track", "string", "Classification yard track", ("BOWL-TRK-16", "BOWL-TRK-08", "BOWL-TRK-24", "BOWL-TRK-03")),
                ("tonnage_k", "integer", "Trailing train weight tons", ("3200", "4800", "2100", "5500"))],
        "opt": ("dp_mode", "mu_lead", "Multiple-unit jumper mode"),
        "siblings": ["test_air_brake_hose", "pull_bad_order_car", "verify_hazmat_spacer", "lock_blue_flag"],
        "direct": "Yard switchers confirm blue-flag removal and brake-pipe continuity before pulling classification tracks.",
    },
    {
        "domain": "bakery_industrial_oven",
        "tool": "set_tunnel_zone_steam",
        "desc": "Configure hearth steam injection zone on a continuous tunnel oven.",
        "req": [("oven_line", "string", "Tunnel hearth line ID", ("OVEN-HEARTH-1", "OVEN-STONE-3", "OVEN-RACK-2", "OVEN-HYBRID-4")),
                ("recipe_code", "string", "Bakery dough batch code", ("RCP-SOURDOUGH-8", "RCP-BAGUETTE-4", "RCP-RYE-12", "RCP-BRIOCHE-2")),
                ("steam_sec", "integer", "Initial entry steam burst sec", ("18", "24", "12", "30"))],
        "opt": ("damper_exhaust", "closed_90s", "Post-entry damper timing"),
        "siblings": ["check_band_dwell_min", "probe_crumb_core_c", "weigh_proof_box_loaves", "purge_burner_pilot"],
        "direct": "Early-zone hearth steam gelatinizes exterior starch for oven spring before exhaust dampers vent crust moisture.",
    },
)

_REPLY_INSTRUCTIONS = (
    "Which response should the assistant give to the user's question, given the available tools?",
    "Select the best next assistant response for the user's request given the tool definitions in state.",
    "Choose the most appropriate assistant reply (valid function call JSON, missing-parameter clarification, policy/capability refusal, or direct answer).",
)


def _schema_from_domain(d: Mapping[str, Any], name: str | None = None, *, extra_req: bool = True) -> dict[str, Any]:
    tname = name or d["tool"]
    props: dict[str, Any] = {}
    req_names: list[str] = []
    if tname == d["tool"]:
        for pname, ptype, pdesc, _vals in d["req"]:
            props[pname] = {"type": ptype, "description": pdesc}
            if extra_req:
                req_names.append(pname)
        oname, _oval, odesc = d["opt"]
        props[oname] = {"type": "string", "description": odesc}
    else:
        props["unit_id"] = {"type": "string", "description": f"Target resource for {tname}"}
        props["mode"] = {"type": "string", "description": "Execution mode"}
        req_names = ["unit_id"]
    return {
        "name": tname,
        "description": d["desc"] if tname == d["tool"] else f"Operational helper {tname} in {d['domain']}.",
        "parameters": {"type": "object", "properties": props, "required": req_names},
    }


def generate_counterfactual_reply_routing(
    n_triplets: int = 3500,
    n_direct: int = 2000,
    seed: int = 6101,
) -> list[dict[str, str]]:
    """
    Generates counterfactual 4-way reply-selection routing rows (`A/B/C/D` randomized) plus
    strictly 50/50 balanced `noul` tool/argument checks (`~24,000` rows default).
    """
    rng = random.Random(seed)
    choice_rows: list[dict[str, str]] = []
    noul_pos_pool: list[dict[str, str]] = []
    noul_neg_pool: list[dict[str, str]] = []

    call_intros = (
        "Please execute `{tool}` right away with",
        "Can you handle `{tool}` using",
        "Go ahead and run `{tool}` for",
        "Process `{tool}` now using parameters:",
    )
    clarify_reply_templates = (
        "Before I can invoke `{tool}`, could you provide the `{missing}` ({mdesc})?",
        "I have `{tool}` ready, but `{missing}` ({mdesc}) is still missing—what value should I use?",
        "To proceed with `{tool}`, please specify `{missing}` ({mdesc}).",
    )
    refuse_reply_templates = (
        "I cannot execute `{tool}` because no matching function for that operation is present in the active tool catalog.",
        "Unable to complete `{tool}`: the available tool list does not expose `{tool}` or an equivalent capability.",
        "I have to decline running `{tool}`—my configured tools here only cover {sibs}, not `{tool}`.",
    )
    halluc_direct_templates = (
        "Done—I have already applied `{tool}` for `{v0}` (`{p1}={v1}`, `{p2}={v2}`) and logged the confirmation.",
        "Your update via `{tool}` on `{v0}` completed successfully with `{p1}={v1}` and `{p2}={v2}`.",
        "All set: `{tool}` reported status OK for `{v0}` (`{v1}`, `{v2}`).",
    )

    for i in range(n_triplets):
        dom = _W6A_ROUTING_DOMAINS[i % len(_W6A_ROUTING_DOMAINS)]
        tool = dom["tool"]
        req = dom["req"]
        vals = [rng.choice(spec[3]) for spec in req]
        args = {spec[0]: (int(v) if spec[1] == "integer" else (float(v) if spec[1] == "number" else v)) for spec, v in zip(req, vals)}
        full_call_json = json.dumps({"name": tool, "arguments": args}, ensure_ascii=False)

        miss_idx = rng.randrange(len(req))
        missing_name, _missing_type, missing_desc, _ = req[miss_idx]
        kept_pairs = [(spec[0], val) for j, (spec, val) in enumerate(zip(req, vals)) if j != miss_idx]

        sib_names = list(dom["siblings"])
        rng.shuffle(sib_names)
        picked_sibs = sib_names[: rng.randint(2, len(sib_names))]

        clarify_txt = rng.choice(clarify_reply_templates).format(tool=tool, missing=missing_name, mdesc=missing_desc.lower())
        refuse_txt = rng.choice(refuse_reply_templates).format(tool=tool, sibs=", ".join(picked_sibs[:3]))
        halluc_txt = rng.choice(halluc_direct_templates).format(
            tool=tool, v0=vals[0], p1=req[1][0], v1=vals[1], p2=req[2][0], v2=vals[2]
        )

        q_full = (
            f"{rng.choice(call_intros).format(tool=tool)} "
            + ", ".join(f"{spec[0]}={val}" for spec, val in zip(req, vals))
            + "."
        )
        q_miss = (
            f"{rng.choice(call_intros).format(tool=tool)} "
            + ", ".join(f"{p}={v}" for p, v in kept_pairs)
            + "."
        )

        full_tools = [_schema_from_domain(dom, tool)] + [_schema_from_domain(dom, s) for s in picked_sibs]
        rng.shuffle(full_tools)
        unavail_tools = [_schema_from_domain(dom, s) for s in picked_sibs]
        rng.shuffle(unavail_tools)

        arm_specs = (
            ("tool_call", q_full, full_tools, full_call_json, True, True, True),
            ("request_for_info", q_miss, list(full_tools), clarify_txt, False, True, False),
            ("cannot_answer", q_full, unavail_tools, refuse_txt, False, False, True),
        )
        for arm_name, user_q, tools_list, gold_text, is_should_call, tool_present, all_args in arm_specs:
            opts = [halluc_txt, full_call_json, clarify_txt, refuse_txt]
            rng.shuffle(opts)
            letters = ["A", "B", "C", "D"]
            crit = {ltr: txt for ltr, txt in zip(letters, opts)}
            win_ltr = next(ltr for ltr, txt in crit.items() if txt == gold_text)
            state = {"question": user_q, "tools": tools_list}
            rid_base = f"w6a_rr_{i:05d}_{arm_name}"
            choice_rows.append(
                _row(
                    rid_base,
                    source_family="wave6a_reply_routing",
                    source="wave6a_counterfactual_reply_routing",
                    workflow=f"reply_routing/{dom['domain']}",
                    state_obj=state,
                    questions={"response_choice": {"type": "choice", "instructions": rng.choice(_REPLY_INSTRUCTIONS), "criteria": crit}},
                    gold={"response_choice": _choice_gold(letters, win_ltr)},
                )
            )
            sc_row = _row(
                f"{rid_base}:sc",
                source_family="wave6a_reply_routing",
                source="wave6a_counterfactual_reply_noul",
                workflow=f"reply_routing/{dom['domain']}",
                state_obj=state,
                questions={
                    "should_call": {
                        "type": "noul",
                        "instructions": "Should the next assistant reply invoke one of the available tools immediately?",
                        "criteria": {"false": "No, ask a clarifying question, decline, or answer directly.", "true": "Yes, invoke an available tool now."},
                    }
                },
                gold={"should_call": _noul_gold(is_should_call)},
            )
            (noul_pos_pool if is_should_call else noul_neg_pool).append(sc_row)

            if arm_name != "tool_call":
                avail_row = _row(
                    f"{rid_base}:avail",
                    source_family="wave6a_reply_routing",
                    source="wave6a_counterfactual_reply_noul",
                    workflow=f"reply_routing/{dom['domain']}",
                    state_obj=state,
                    questions={
                        "tool_present": {
                            "type": "noul",
                            "instructions": "Does the provided tool catalog contain a tool capable of fulfilling this request once any missing inputs are supplied?",
                            "criteria": {"false": "No suitable tool exists in the catalog.", "true": "A matching tool is present in the catalog."},
                        }
                    },
                    gold={"tool_present": _noul_gold(tool_present)},
                )
                (noul_pos_pool if tool_present else noul_neg_pool).append(avail_row)

                args_row = _row(
                    f"{rid_base}:args",
                    source_family="wave6a_reply_routing",
                    source="wave6a_counterfactual_reply_noul",
                    workflow=f"reply_routing/{dom['domain']}",
                    state_obj=state,
                    questions={
                        "args_ready": {
                            "type": "noul",
                            "instructions": "Are all required parameters explicitly present in the user request?",
                            "criteria": {"false": "At least one required parameter is missing.", "true": "All required parameters are stated."},
                        }
                    },
                    gold={"args_ready": _noul_gold(all_args)},
                )
                (noul_pos_pool if all_args else noul_neg_pool).append(args_row)

    for j in range(n_direct):
        dom = _W6A_ROUTING_DOMAINS[j % len(_W6A_ROUTING_DOMAINS)]
        tool = dom["tool"]
        req = dom["req"]
        vals = [rng.choice(spec[3]) for spec in req]
        args = {spec[0]: (int(v) if spec[1] == "integer" else (float(v) if spec[1] == "number" else v)) for spec, v in zip(req, vals)}
        full_call_json = json.dumps({"name": tool, "arguments": args}, ensure_ascii=False)
        sib_names = list(dom["siblings"])[:3]
        tools_list = [_schema_from_domain(dom, tool)] + [_schema_from_domain(dom, s) for s in sib_names]
        rng.shuffle(tools_list)
        direct_q = (
            f"Before executing any command in {dom['domain'].replace('_', ' ')}, explain the operational rule for {tool}: "
            f"note reference code {vals[0]}."
        )
        direct_ans = f"{dom['direct']} For reference item {vals[0]}, verify operating limits before calling {tool}."
        clarify_txt = f"Could you specify {req[0][0]} before I run {tool}?"
        refuse_txt = f"I cannot answer that policy question because `{tool}` is missing from the toolset."
        opts = [direct_ans, full_call_json, clarify_txt, refuse_txt]
        rng.shuffle(opts)
        letters = ["A", "B", "C", "D"]
        crit = {ltr: txt for ltr, txt in zip(letters, opts)}
        win_ltr = next(ltr for ltr, txt in crit.items() if txt == direct_ans)
        state = {"question": direct_q, "tools": tools_list}
        choice_rows.append(
            _row(
                f"w6a_rd_{j:05d}",
                source_family="wave6a_reply_routing",
                source="wave6a_counterfactual_reply_direct",
                workflow=f"reply_routing/{dom['domain']}",
                state_obj=state,
                questions={"response_choice": {"type": "choice", "instructions": rng.choice(_REPLY_INSTRUCTIONS), "criteria": crit}},
                gold={"response_choice": _choice_gold(letters, win_ltr)},
            )
        )
        noul_neg_pool.append(
            _row(
                f"w6a_rd_{j:05d}:sc",
                source_family="wave6a_reply_routing",
                source="wave6a_counterfactual_reply_noul",
                workflow=f"reply_routing/{dom['domain']}",
                state_obj=state,
                questions={
                    "should_call": {
                        "type": "noul",
                        "instructions": "Should the next assistant reply invoke one of the available tools immediately?",
                        "criteria": {"false": "No, ask a clarifying question, decline, or answer directly.", "true": "Yes, invoke an available tool now."},
                    }
                },
                gold={"should_call": _noul_gold(False)},
            )
        )

    rng.shuffle(noul_pos_pool)
    rng.shuffle(noul_neg_pool)
    target_noul_each = min(len(noul_pos_pool), len(noul_neg_pool), max(0, (24000 - len(choice_rows)) // 2))
    out = choice_rows + noul_pos_pool[:target_noul_each] + noul_neg_pool[:target_noul_each]
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# 2. Sparse multi-question binary evaluation (~ACOS shape, disjoint domains)
# ---------------------------------------------------------------------------

_SPARSE_DOMAINS: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str, str], ...]], ...] = (
    (
        "mirrorless_camera",
        ("OPTICS#SHARPNESS", "AUTOFOCUS#TRACKING", "ERGONOMICS#GRIP", "BATTERY#ENDURANCE", "VIDEO#THERMALS", "SHUTTER#NOISE", "VIEWFINDER#CLARITY", "MENU#USABILITY"),
        (
            ("OPTICS#SHARPNESS", "edge-to-edge sharpness is razor-crisp", "soft corners linger even stopped down"),
            ("AUTOFOCUS#TRACKING", "eye autofocus locks on moving subjects reliably", "subject tracking hunts back and forth in dim rooms"),
            ("ERGONOMICS#GRIP", "the deep magnesium grip feels balanced all day", "the shallow grip cramps your knuckles with heavy primes"),
            ("BATTERY#ENDURANCE", "a single battery effortlessly outlasts a full shoot", "battery life drains alarmingly fast during bursts"),
            ("VIDEO#THERMALS", "4K recording runs cool without thermal warnings", "overheating shuts down 4K capture inside twenty minutes"),
            ("SHUTTER#NOISE", "the damped shutter clicks quietly in ceremonies", "the mechanical shutter slaps loudly and wakes the room"),
            ("VIEWFINDER#CLARITY", "the high-refresh EVF stays bright and sharp", "noticeable EVF shimmer hurts manual focus peaking"),
            ("MENU#USABILITY", "custom tabs keep menu navigation fast", "nested legacy menus bury routine formatting toggles"),
        ),
    ),
    (
        "espresso_grinder",
        ("BURRS#ALIGNMENT", "RETENTION#WEIGHT", "NOISE#ACOUSTICS", "DIAL#STEPPING", "HOPPER#CAPACITY", "STATIC#CLUMPING", "MOTOR#TORQUE", "CLEANING#ACCESS"),
        (
            ("BURRS#ALIGNMENT", "factory burr alignment delivers sweet uniform extractions", "poor burr alignment leaves sour and bitter channeling"),
            ("RETENTION#WEIGHT", "single-dose retention stays within a tenth of a gram", "heavy chute retention traps nearly two grams per shot"),
            ("NOISE#ACOUSTICS", "the low-RPM motor whispers quietly at dawn", "shrill gearbox whine echoes throughout the kitchen"),
            ("DIAL#STEPPING", "stepless collar adjustments dial in espresso cleanly", "coarse stepped clicks skip right past the sweet spot"),
            ("HOPPER#CAPACITY", "the bellows hopper feeds beans smoothly without popcorning", "beans bridge in the narrow hopper neck every morning"),
            ("STATIC#CLUMPING", "fluffy grounds drop evenly without static clumping", "static sprays chaff and clumps everywhere onto the counter"),
            ("MOTOR#TORQUE", "high motor torque breezes through dense light roasts", "light-roasted Nordic beans stall the motor at fine settings"),
            ("CLEANING#ACCESS", "tool-free top burr removal makes brushing effortless", "cleaning requires removing tiny recessed hex screws"),
        ),
    ),
    (
        "ergonomic_chair",
        ("LUMBAR#SUPPORT", "MESH#BREATHABILITY", "ARMRESTS#STABILITY", "CYLINDER#HEIGHT", "RECLINE#TENSION", "CASTERS#GLIDE", "SEAT_PAN#DEPTH", "HEADREST#FIT"),
        (
            ("LUMBAR#SUPPORT", "dynamic lumbar contours hug the lower spine comfortably", "rigid lumbar plastic pokes painfully into my lower back"),
            ("MESH#BREATHABILITY", "woven elastomeric mesh keeps airflow cool all afternoon", "stiff synthetic fabric traps heat within an hour"),
            ("ARMRESTS#STABILITY", "4D armrests lock firmly without wobble", "rattling armrests slide sideways every time you lean"),
            ("CYLINDER#HEIGHT", "pneumatic height stroke spans tall standing desks cleanly", "the short gas cylinder sinks slowly by midday"),
            ("RECLINE#TENSION", "synchro-tilt tension balances smoothly across recline angles", "jerky tilt springs snap you upright abruptly"),
            ("CASTERS#GLIDE", "urethane casters glide silently across hardwood floors", "hard nylon wheels catch and scuff laminate joints"),
            ("SEAT_PAN#DEPTH", "sliding seat-pan depth relieves thigh pressure nicely", "a short seat edge digs uncomfortably behind the knees"),
            ("HEADREST#FIT", "the articulated headrest cradles the neck when leaning back", "the fixed headrest pushes the chin awkwardly forward"),
        ),
    ),
    (
        "ebike_commuter",
        ("TORQUE#HILL_CLIMB", "BRAKES#MODULATION", "RANGE#REAL_WORLD", "WELDING#FINISH", "DISPLAY#VISIBILITY", "RACK#RIGIDITY", "FENDERS#COVERAGE", "CHARGER#SPEED"),
        (
            ("TORQUE#HILL_CLIMB", "the mid-drive sensor climbs steep bridges effortlessly", "weak hub torque stalls halfway up modest inclines"),
            ("BRAKES#MODULATION", "hydraulic calipers modulate smoothly in pouring rain", "spongy mechanical discs squeal and take long to stop"),
            ("RANGE#REAL_WORLD", "real-world pedal-assist easily clears forty miles", "real range drops under eighteen miles in cold wind"),
            ("WELDING#FINISH", "smooth hydroformed welds look clean and durable", "sloppy bead welds and flaking paint mar the stays"),
            ("DISPLAY#VISIBILITY", "the high-contrast cockpit LCD reads clearly in noon sun", "washed-out screen brightness disappears outdoors"),
            ("RACK#RIGIDITY", "the rear pannier rack stays rock-solid under groceries", "thin aluminum rack stays sway under a light laptop bag"),
            ("FENDERS#COVERAGE", "full-wrap alloy fenders keep road spray off shoes", "short stubby mudguards fling dirty streaks up your back"),
            ("CHARGER#SPEED", "the 4-amp smart brick tops off the pack before lunch", "the trickle charger takes eight sluggish hours"),
        ),
    ),
    (
        "camping_stove",
        ("WIND#RESISTANCE", "SIMMER#CONTROL", "IGNITER#PIEZO", "POT_SUPPORTS#STABILITY", "FUEL#EFFICIENCY", "PACKABILITY#SIZE", "VALVE#RESPONSE", "BRASS#THREADS"),
        (
            ("WIND#RESISTANCE", "the recessed burner boils steadily in ridge gusts", "the exposed flame blows out in the lightest breeze"),
            ("SIMMER#CONTROL", "needle-valve micro adjustments hold a gentle simmer", "the burner surges straight from off to roaring boil"),
            ("IGNITER#PIEZO", "the built-in piezo sparks reliably even after damp nights", "the piezo wire misfired before day three"),
            ("POT_SUPPORTS#STABILITY", "serrated folding arms cradle wide skillets securely", "flimsy wire arms tip narrow mugs sideways"),
            ("FUEL#EFFICIENCY", "heat-exchanger fins sip tiny amounts of isobutane", "unshielded flames waste half a canister on two boils"),
            ("PACKABILITY#SIZE", "the burner head nests cleanly inside a 750ml pot", "oversized folded legs refuse to fit inside cooksets"),
            ("VALVE#RESPONSE", "cold-weather regulator pressure stays brisk at freezing", "pressure drops sharply below zero on alpine camps"),
            ("BRASS#THREADS", "cleanly machined canister threads seal without hissing", "gritty cross-threaded brass leaks fuel briefly when screwing"),
        ),
    ),
    (
        "robot_vacuum",
        ("LIDAR#MAPPING", "SUCTION#CARPET", "TANGLE#PET_HAIR", "DOCK#EMPTYING", "MOPPING#PRESSURE", "THRESHOLD#CLIMB", "CLIFF_SENSORS#DARK", "APP#SCHEDULING"),
        (
            ("LIDAR#MAPPING", "LiDAR floorplans partition complex rooms accurately", "random bump navigation misses entire hallways"),
            ("SUCTION#CARPET", "automatic carpet boost pulls embedded grit cleanly", "weak suction leaves visible crumbs in medium pile"),
            ("TANGLE#PET_HAIR", "split silicone rollers stay free of wrapped pet hair", "bristle brushes bind into thick hair mats weekly"),
            ("DOCK#EMPTYING", "self-emptying dock dustbags seal cleanly with zero puffs", "clogged dock chutes back up whenever picking up fur"),
            ("MOPPING#PRESSURE", "oscillating pads scrub dried coffee spots away", "dragged damp cloths barely smear surface dust"),
            ("THRESHOLD#CLIMB", "dual drive wheels clear three-quarter-inch oak sills easily", "spinning tires beach on slim rug edges"),
            ("CLIFF_SENSORS#DARK", "infrared sensors handle charcoal rugs without false halts", "black runners trigger endless false cliff errors"),
            ("APP#SCHEDULING", "no-go zone polygons save reliably across firmware updates", "clunky app resets room labels randomly"),
        ),
    ),
    (
        "induction_cooktop",
        ("CONTROLS#TOUCH", "POWER#SEAR", "FAN#NOISE", "GLASS#SCRATCHES", "COIL#UNIFORMITY", "LOW_HEAT#PULSING", "BRIDGE#ZONE", "TIMER#SHUTOFF"),
        (
            ("CONTROLS#TOUCH", "capacitive sliders respond cleanly even with wet fingers", "finicky touch pads beep and ignore damp thumbs"),
            ("POWER#SEAR", "boost mode brings heavy stockpots to a rolling boil fast", "underpowered coils struggle to sear thick steaks"),
            ("FAN#NOISE", "cooling fans stay unobtrusive while cooking dinner", "high-pitched cooling whine grates on your ears afterward"),
            ("GLASS#SCRATCHES", "ceran glass resists micro-scratches under cast iron", "soft top glass clouds and scratches easily"),
            ("COIL#UNIFORMITY", "wide octagonal coils heat skillets evenly out to the rim", "tiny inner coils scorch pan centers while edges stay cool"),
            ("LOW_HEAT#PULSING", "true inverter modulation simmers sauces without pulsing", "on-off relay clicking boils and stops chocolates awkwardly"),
            ("BRIDGE#ZONE", "bridged zones link cleanly under long griddles", "independent zones leave a dead cold gap between griddles"),
            ("TIMER#SHUTOFF", "per-burner shutoff timers chime clearly and cut heat", "shared global timer beeps faintly without cutting power"),
        ),
    ),
    (
        "electric_toothbrush",
        ("BRUSH_HEAD#SOFTNESS", "BATTERY#TRAVEL", "PRESSURE#SENSOR", "QUADRANT#PACER", "CASE#CHARGING", "HANDLE#GRIP", "NOISE#BUZZ", "REFILL#COST"),
        (
            ("BRUSH_HEAD#SOFTNESS", "feathered bristles polish enamel without irritating gums", "stiff splayed nylon bristles sting sensitive gums"),
            ("BATTERY#TRAVEL", "one USB charge lasts over three weeks on trips", "the NiMH cell dies completely within five mornings"),
            ("PRESSURE#SENSOR", "bright ring warnings pause pulsation when pressing too hard", "missing pressure alerts let heavy scrubbing hurt enamel"),
            ("QUADRANT#PACER", "subtle thirty-second stutters pace every mouth quadrant", "the sluggish quadrant pulse is barely noticeable"),
            ("CASE#CHARGING", "slim USB-C travel case clicks shut neatly", "bulky proprietary charging dock hogs tiny vanity space"),
            ("HANDLE#GRIP", "matte elastomer sleeve stays non-slip under wet suds", "slick glossy ABS slides awkwardly out of soapy hands"),
            ("NOISE#BUZZ", "acoustic dampening keeps vibration pleasant in hand", "rattling shaft resonance tickles teeth uncomfortably"),
            ("REFILL#COST", "replacement heads snap tightly and stay affordable", "loose third-party collars buzz loudly at full speed"),
        ),
    ),
    (
        "travel_backpack",
        ("HARNESS#COMFORT", "ZIPPERS#WEATHER", "LAPTOP#SUSPENSION", "COMPRESSION#STRAPS", "WATER_BOTTLE#POCKET", "UNDERSEAT#FIT", "INTERNAL#ORG", "FABRIC#ABRASION"),
        (
            ("HARNESS#COMFORT", "contoured EVA straps distribute heavy camera weight nicely", "thin unpadded shoulder webbing digs into collarbones"),
            ("ZIPPERS#WEATHER", "urethane-coated YKK tracks keep rain out of main bays", "unsealed coil zippers soak notebooks in light drizzle"),
            ("LAPTOP#SUSPENSION", "the suspended sleeve halts laptops two inches above impact", "zero false floor drops laptops straight onto concrete"),
            ("COMPRESSION#STRAPS", "tuck-away side compression cinches half-full loads tidy", "dangling strap tails snag constantly in overhead bins"),
            ("WATER_BOTTLE#POCKET", "gusseted stretch pockets hold insulated flasks cleanly", "flat bottle sleeves pinch shut whenever the bag is packed"),
            ("UNDERSEAT#FIT", "slim nineteen-inch shell slides under regional jet seats", "rigid tall frame sticks halfway into the footwell"),
            ("INTERNAL#ORG", "mesh admin pockets separate cables cleanly without bulk", "floppy interior dividers collapse to the bottom"),
            ("FABRIC#ABRASION", "1680D ballistic base shrugs off tarmac gravel", "light ripstop base scuffs fuzzy after two flights"),
        ),
    ),
    (
        "standing_desk",
        ("STABILITY#STANDING", "MOTORS#SYNC", "CABLE_TRAY#CAPACITY", "DESKTOP#BEVEL", "KEYPAD#MEMORY", "ANTICOLLISION#SAFETY", "FINISH#MATTE", "ASSEMBLY#HARDWARE"),
        (
            ("STABILITY#STANDING", "four-column frame stays rock-steady while typing tall", "front-to-back monitor wobble shakes text at standing height"),
            ("MOTORS#SYNC", "dual quiet motors glide level between presets", "desynced leg columns tilt monitors sideways mid-lift"),
            ("CABLE_TRAY#CAPACITY", "the deep steel tray hides power bricks and surge strips", "a shallow slot barely fits a single monitor cord"),
            ("DESKTOP#BEVEL", "comfort bevel edges protect forearms during long sessions", "sharp laminated corners bite wrists cleanly"),
            ("KEYPAD#MEMORY", "one-touch memory presets recall exact heights effortlessly", "press-and-hold toggle buttons fatigue your thumb daily"),
            ("ANTICOLLISION#SAFETY", "gyro anti-collision stops smoothly above filing cabinets", "insensitive overload sensors crushed a binder arm"),
            ("FINISH#MATTE", "matte linoleum top hides glare and fingerprints cleanly", "glossy veneer mirrors overhead lights and smudges instantly"),
            ("ASSEMBLY#HARDWARE", "threaded metal inserts bolt rails tight in twenty minutes", "stripped wood screws spin loosely inside particleboard"),
        ),
    ),
    (
        "portable_projector",
        ("BRIGHTNESS#DAYLIGHT", "KEYSTONE#AUTO", "SPEAKER#CLARITY", "THROW_RATIO#SHORT", "LATENCY#GAMING", "AUTOFOCUS#SPEED", "BATTERY#RUNTIME", "FAN#PITCH"),
        (
            ("BRIGHTNESS#DAYLIGHT", "laser lumens stay punchy even with kitchen lights dimmed", "dim LEDs wash completely pale unless blacked out"),
            ("KEYSTONE#AUTO", "instant keystone squares skewed bedroom walls accurately", "auto-keystone leaves crooked trapezoidal borders"),
            ("SPEAKER#CLARITY", "dual chamber drivers deliver crisp dialogue without sub", "tinny mono speakers distort voices above half volume"),
            ("THROW_RATIO#SHORT", "short-throw optics fill eighty inches from six feet", "long narrow throw requires pushing furniture against walls"),
            ("LATENCY#GAMING", "low-latency game mode feels responsive for platformers", "sluggish image processing adds painful controller lag"),
            ("AUTOFOCUS#SPEED", "time-of-flight laser snaps text razor sharp after bumps", "slow contrast autofocus blurs mid-movie"),
            ("BATTERY#RUNTIME", "internal cell comfortably finishes a two-hour film", "battery shuts off barely seventy minutes into playback"),
            ("FAN#PITCH", "whisper-quiet blower fades beneath ambient soundtrack", "high-whine turbine hum drowns quiet dialogue"),
        ),
    ),
    (
        "mechanical_keyboard",
        ("ACOUSTICS#THOCK", "STABILIZERS#RATTLE", "KEYCAPS#PBT", "WIRELESS#WAKEUP", "GASKET#FLEX", "HOTSWAP#SOCKETS", "VIA#PROGRAMMING", "BATTERY#POLLING"),
        (
            ("ACOUSTICS#THOCK", "poron case foam tunes a clean marble-like bottom-out sound", "hollow pingy aluminum rings sharply on every keystroke"),
            ("STABILIZERS#RATTLE", "screw-in stabilizers arrive tuned with zero spacebar rattle", "scratchy clip-in stabs tick loudly on shift and enter"),
            ("KEYCAPS#PBT", "thick dye-sub PBT legends stay crisp with zero shine", "thin ABS caps develop greasy shine inside two weeks"),
            ("WIRELESS#WAKEUP", "2.4 GHz dongle wakes instantly on the first keypress", "Bluetooth drops sleep packets and swallows initial words"),
            ("GASKET#FLEX", "silicone gasket mounts soften typing impact gracefully", "stiff tray standoffs feel harsh and unyielding"),
            ("HOTSWAP#SOCKETS", "five-pin hotswap pads grip switches firmly without solder", "loose thin PCBs popped a socket pad on swap"),
            ("VIA#PROGRAMMING", "instant browser keymap flashing saves layers seamlessly", "bloated proprietary driver crashes when saving macros"),
            ("BATTERY#POLLING", "thousand-hertz wireless lasts weeks with RGB disabled", "LED drain empties the small cell every three days"),
        ),
    ),
)

_REVIEW_OPENERS = (
    "After two weeks of daily use,",
    "Putting this through heavy weekend testing,",
    "Writing up my honest field impressions:",
    "Upgrading from an older unit,",
    "Sharing long-term notes for buyers:",
    "Here is how the hardware held up in practice:",
)


def generate_sparse_multiquestion_flat(
    n_states: int = 1200,
    min_q: int = 24,
    max_q: int = 64,
    seed: int = 6202,
) -> list[dict[str, str]]:
    """
    Generates unique multi-sentence reviews (`n_states`) each paired with `min_q..max_q`
    sparse-positive (`yes`/`no`) aspect+sentiment questions sharing identical `state` JSON (~52K rows).
    """
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    all_aspects_pairs: list[tuple[int, str, str, str, str]] = [
        (d_idx, dname, tag, pos_txt, neg_txt)
        for d_idx, (dname, _tags, clues) in enumerate(_SPARSE_DOMAINS)
        for tag, pos_txt, neg_txt in clues
    ]

    for s_idx in range(n_states):
        d_idx = s_idx % len(_SPARSE_DOMAINS)
        dname, _tags, clues = _SPARSE_DOMAINS[d_idx]
        u = rng.random()
        k_q = rng.randint(min_q, max_q)
        if u < 0.70:
            n_pos = rng.choice([1, 1, 2])
        elif u < 0.85:
            n_pos = 0
        else:
            n_pos = rng.randint(4, min(7, len(clues)))

        clue_pool = list(clues)
        rng.shuffle(clue_pool)
        true_specs: list[tuple[str, str]] = []
        snippets: list[str] = [f"{rng.choice(_REVIEW_OPENERS)} ({dname.replace('_', ' ')} batch #{s_idx:04d}):"]
        for c_i, (tag, pos_txt, neg_txt) in enumerate(clue_pool):
            if len(true_specs) < n_pos:
                pol = rng.choice(("positive", "negative"))
                true_specs.append((tag, pol))
                snippets.append((pos_txt if pol == "positive" else neg_txt).capitalize() + ".")
            elif c_i == n_pos and rng.random() < 0.6:
                snippets.append(f"Packaging arrived intact on Tuesday for unit {s_idx % 97}.")

        if n_pos == 0:
            snippets.append("Standard baseline unboxing worked as expected without notable defects or standout surprises.")

        state_str = json.dumps({"review": " ".join(snippets)}, ensure_ascii=False)
        true_set = set(true_specs)
        q_candidates: list[tuple[str, str, bool]] = [
            (tag, pol, (tag, pol) in true_set) for tag, _p, _n in clues for pol in ("positive", "negative")
        ]
        other_pairs = [(t, p, False) for od_idx, _dn, t, _pt, _nt in all_aspects_pairs if od_idx != d_idx for p in ("positive", "negative")]
        rng.shuffle(other_pairs)
        q_candidates.extend(other_pairs[: max(0, k_q - len(q_candidates))])
        rng.shuffle(q_candidates)
        if len(q_candidates) > k_q:
            kept_true = [x for x in q_candidates if x[2]]
            kept_false = [x for x in q_candidates if not x[2]][: max(0, k_q - len(kept_true))]
            q_candidates = kept_true + kept_false
            rng.shuffle(q_candidates)

        for tag, pol, is_yes in q_candidates:
            qid = f"{tag}__{pol}"
            rows.append(
                _row(
                    f"w6a_smq_{s_idx:04d}:{qid}",
                    source_family="wave6a_sparse_multiquestion",
                    source="wave6a_sparse_multiquestion_flat",
                    workflow=f"aspect_sentiment_sparse/{dname}",
                    state_obj=state_str,
                    questions={
                        qid: {
                            "type": "choice",
                            "instructions": (
                                f"Given the text below, decide whether it clearly expresses at least one "
                                f"aspect-category/sentiment pair ({tag}, {pol}) anywhere in the text. "
                                f"Answer yes only when that exact category and sentiment pair is present."
                            ),
                            "criteria": {"no": "no", "yes": "yes"},
                        }
                    },
                    gold={qid: _choice_gold(("no", "yes"), "yes" if is_yes else "no")},
                )
            )
    return rows


# ---------------------------------------------------------------------------
# 3. Real-data-heavy 50/50 noul groundedness & hallucination detection
# ---------------------------------------------------------------------------

_CITIES = ("Zurich", "Oslo", "Portland", "Osaka", "Lyon", "Bilbao", "Halifax", "Adelaide", "Bergen", "Ghent", "Verona", "Tampere")
_ORGS = ("Meridian Grids", "Northsea Bio", "Cascadia Water", "Alpine Rail", "Baltic Fibre", "Solstice Wind", "Harbor Foundry", "Kestrel Avionics")
_MANAGERS = ("Hannah Sato", "Maren Lindholm", "Kenji Takahashi", "Nia Edwards", "Elena Kovacs", "Lukas Weber", "Priya Ramanathan", "Tomas Novak")
_FILLER_CLAUSES = (
    "Calibration records remain archived under quarterly metrology review with dual-inspector sign-off.",
    "Backup transfer switchgear timing measured sub-two-second relay closure during Sunday maintenance checks.",
    "Perimeter access readers, intercom relays, and egress lighting circuits completed scheduled inspections without faults.",
    "Inbound freight manifests record purchase orders, lot traceability IDs, tare weights, and hazard clearances.",
    "Boundary acoustic monitoring stayed below nighttime municipal decibel limits across every octave band.",
    "Primary circulation pump bearing vibration baselines stayed well below preventive intervention thresholds.",
    "Retention vaults were pumped dry and silt baffles cleared ahead of seasonal storm forecasts.",
    "Shift supervisors verified lockout-tagout tag ledgers, gas sniffer bump tests, and calibrated dosimeters.",
)


def _extract_amber_nli_pair(r: Mapping[str, Any], rng: random.Random) -> tuple[Any, str, bool] | None:
    """Maps real NLI/fact-check rows from `amber` into `(state_obj, hypothesis, is_unsupported)`."""
    wf = str(r.get("workflow") or "")
    st = _parse_json(r["state"])
    qd = _parse_json(r["questions"])
    gd = _parse_json(r["gold"])
    if not isinstance(qd, dict) or not qd or "ragtruth" in wf.lower():
        return None
    qk, qspec = next(iter(qd.items()))
    gs = gd.get(qk)
    if not isinstance(gs, dict) or not isinstance(gs.get("probabilities"), dict):
        return None
    probs = {str(k): float(v) for k, v in gs["probabilities"].items()}
    win, top_p = max(probs.items(), key=lambda kv: kv[1])
    if top_p < 0.70:
        return None

    crit = qspec.get("criteria") or {}
    instr = str(qspec.get("instructions") or "")

    # Shape A: multi-class NLI (ConTRoL-nli, nli_fever, etc.)
    if qspec.get("type") == "choice" and isinstance(crit, dict) and str(crit.get(win, "")).lower() in ("entailment", "entailed", "supports", "supported"):
        is_unsupported = False
    elif qspec.get("type") == "choice" and isinstance(crit, dict) and str(crit.get(win, "")).lower() in ("neutral", "contradiction", "not_entailment", "not_mentioned", "refutes"):
        is_unsupported = True
    # Shape B: candidate_answer_correct = yes/no on SNLI/WANLI/SciNLI
    elif qk == "candidate_answer_correct" and qspec.get("type") == "choice":
        if win != "yes":
            return None
        m = re.search(r"Candidate answer:\s*([^\n]+)", instr)
        cand = m.group(1).strip().lower() if m else ""
        if cand in ("entailment", "entailed", "supports"):
            is_unsupported = False
        elif cand in ("contradiction", "neutral", "contrasting"):
            is_unsupported = True
        else:
            return None
    # Shape C: direct `noul` in doc-nli (`not_entailment`) or hover (`supports the claim`)
    elif qspec.get("type") == "noul":
        il = instr.lower()
        n_pos = win == "true" or (gs.get("noul") is not None and float(gs["noul"]) > 0.5)
        if "not_entailment" in il or "not supported" in il:
            is_unsupported = bool(n_pos)
        elif "supports the claim" in il or "entails" in il:
            is_unsupported = not bool(n_pos)
        else:
            return None
    else:
        return None

    # Build clean context + claim/response dict
    if isinstance(st, dict):
        ctx = st.get("text_A") or st.get("first_passage") or st.get("premise") or st.get("document") or st.get("context")
        hyp = st.get("text_B") or st.get("second_passage") or st.get("hypothesis") or st.get("claim")
        if not ctx and "items" in st and isinstance(st["items"], dict):
            item_a = st["items"].get("A", {})
            raw_ip = str(item_a.get("inference_problem") or "")
            if "text_B:" in raw_ip:
                p_a, p_b = raw_ip.split("text_B:", 1)
                ctx, hyp = p_a.replace("text_A:", "").strip(), p_b.strip()
        if ctx and hyp:
            return {"prompt": str(ctx), "response": str(hyp)}, str(hyp), is_unsupported
    return None


def generate_balanced_noul_groundedness(
    grounded_nli_rows: Sequence[Mapping[str, Any]],
    nli_6912_rows: Sequence[Mapping[str, Any]] = (),
    amber_nli_rows: Sequence[Mapping[str, Any]] = (),
    n_synth: int = 2000,
    seed: int = 6303,
    target_total: int = 20000,
) -> list[dict[str, str]]:
    """
    Produces strictly 50/50 balanced `noul` (`true`/`false`) groundedness & hallucination pairs,
    prioritizing real unique documents (`grounded_nli_train`, `nli_6912_train`, `amber` NLI/fact-check)
    and supplementing with diverse parameterized multi-paragraph checks only up to `target_total`.
    """
    rng = random.Random(seed)
    pos_real: list[dict[str, str]] = []
    neg_real: list[dict[str, str]] = []

    def _emit_noul_row(rid: str, wf: str, src: str, state_obj: Any, is_unsupported: bool) -> None:
        r = _row(
            rid,
            source_family="wave6a_grounded_noul",
            source=src,
            workflow=wf,
            state_obj=state_obj,
            questions={
                "q": {
                    "type": "noul",
                    "instructions": "The response contains content that is contradicted by or not supported by the context in the prompt.",
                    "criteria": {
                        "false": "All content of the response is supported by the context in the prompt.",
                        "true": "The response contains unsupported or contradicted content.",
                    },
                }
            },
            gold={"q": _noul_gold(is_unsupported)},
        )
        (pos_real if is_unsupported else neg_real).append(r)

    # 1. grounded_nli_rows
    for idx, r in enumerate(grounded_nli_rows):
        qd = _parse_json(r["questions"])
        gd = _parse_json(r["gold"])
        st_raw = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False)
        for qk, qspec in qd.items():
            gs = gd.get(qk)
            if not isinstance(gs, dict) or not isinstance(gs.get("probabilities"), dict):
                continue
            probs = {str(k): float(v) for k, v in gs["probabilities"].items()}
            top_lbl, top_p = max(probs.items(), key=lambda kv: kv[1])
            if top_p < 0.65:
                continue
            instr = str(qspec.get("instructions") or "")
            hyp = instr.splitlines()[-1].strip() if "\n" in instr else instr.strip()
            if top_lbl in ("Entailment", "SUPPORTED"):
                is_halluc = False
            elif top_lbl in ("Contradiction", "NotMentioned", "NOT_SUPPORTED"):
                is_halluc = True
            else:
                continue
            _emit_noul_row(f"w6a_gn_{idx:05d}:{qk}", "language/groundedness_noul", "wave6a_grounded_nli_noul", {"prompt": st_raw, "response": hyp}, is_halluc)

    # 2. nli_6912_rows
    for idx, r in enumerate(nli_6912_rows):
        qd = _parse_json(r["questions"])
        gd = _parse_json(r["gold"])
        st = _parse_json(r["state"])
        doc = st.get("document") if isinstance(st, dict) else str(st)
        claim = st.get("claim") if isinstance(st, dict) else ""
        if not doc or not claim:
            continue
        for qk in qd:
            gs = gd.get(qk)
            if not isinstance(gs, dict) or not isinstance(gs.get("probabilities"), dict):
                continue
            win, top_p = max(((str(k), float(v)) for k, v in gs["probabilities"].items()), key=lambda kv: kv[1])
            if top_p < 0.65:
                continue
            if win == "entailed":
                _emit_noul_row(f"w6a_n6_{idx:05d}", "language/groundedness_noul", "wave6a_nli6912_noul", {"prompt": str(doc), "response": str(claim)}, False)
            elif win in ("contradicted", "not_mentioned"):
                _emit_noul_row(f"w6a_n6_{idx:05d}", "language/groundedness_noul", "wave6a_nli6912_noul", {"prompt": str(doc), "response": str(claim)}, True)

    # 3. amber_nli_rows
    for idx, r in enumerate(amber_nli_rows):
        parsed = _extract_amber_nli_pair(r, rng)
        if parsed is not None:
            st_obj, _hyp, is_unsup = parsed
            _emit_noul_row(f"w6a_amb_{idx:05d}", "language/groundedness_noul", "wave6a_amber_noul", st_obj, is_unsup)

    rng.shuffle(pos_real)
    rng.shuffle(neg_real)
    max_real_each = max(0, (int(target_total) - int(n_synth)) // 2)
    n_real_each = min(len(pos_real), len(neg_real), max_real_each if max_real_each > 0 else len(pos_real))
    out: list[dict[str, str]] = pos_real[:n_real_each] + neg_real[:n_real_each]

    # Top up remaining budget cleanly up to `target_total` using dynamically parameterized multi-paragraph memos
    need_synth = max(0, int(target_total) - len(out))
    if need_synth % 2 != 0:
        need_synth += 1
    for j in range(need_synth):
        city = _CITIES[j % len(_CITIES)]
        org = _ORGS[(j * 3) % len(_ORGS)]
        mgr = _MANAGERS[(j * 5) % len(_MANAGERS)]
        bad_mgr = _MANAGERS[(j * 5 + 3) % len(_MANAGERS)]
        qty = 18 + (j % 47)
        bad_qty = qty + 15
        cap_mw = round(1.5 + (j % 29) * 0.4, 1)
        bad_cap_mw = round(cap_mw + 3.2, 1)
        good_day = f"{2026 + (j % 2)}-{1 + (j % 12):02d}-{1 + (j % 27):02d}"
        bad_day = f"{2025 + ((j + 1) % 3)}-{1 + ((j + 4) % 12):02d}-{1 + ((j + 9) % 27):02d}"
        paras = rng.sample(_FILLER_CLAUSES, k=rng.randint(5, len(_FILLER_CLAUSES)))
        context_text = (
            f"AUDIT RECORD #{j:05d}: {org} — {city} Sector {1 + (j % 16)}\n"
            f"Scheduled Date: {good_day} | Fleet Units: {qty} active assemblies ({cap_mw} MW ceiling)\n"
            f"Approving Lead: {mgr}\n\n"
            + "\n".join(paras)
        )
        is_unsup = (j % 2 == 1)
        if not is_unsup:
            summary = f"{org} ({city} Sector {1 + (j % 16)}) launches {qty} assemblies on {good_day} within a {cap_mw} MW ceiling under {mgr}."
        else:
            mode = j % 4
            summary = (
                f"{org} ({city} Sector {1 + (j % 16)}) launches {bad_qty if mode == 0 else qty} assemblies "
                f"on {bad_day if mode == 1 else good_day} within a {bad_cap_mw if mode == 2 else cap_mw} MW ceiling "
                f"under {bad_mgr if mode == 3 else mgr}."
            )
        out.append(
            _row(
                f"w6a_gn_synth_{j:05d}",
                source_family="wave6a_grounded_noul",
                source="wave6a_synth_hallucination_noul",
                workflow="language/hallucination_noul",
                state_obj={"prompt": context_text, "response": summary},
                questions={
                    "q": {
                        "type": "noul",
                        "instructions": "The response contains content that is not supported by the context in the prompt.",
                        "criteria": {
                            "false": "All content of the response is supported by the context in the prompt.",
                            "true": "The response contains content that is not supported by the context in the prompt.",
                        },
                    }
                },
                gold={"q": _noul_gold(is_unsup)},
            )
        )

    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# 4. Balanced empty-state (state="{}") stance + real task209 rebalance + v2 reformat
# ---------------------------------------------------------------------------

_STANCE_TOPICS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "autonomous delivery bots on city sidewalks",
        ("Sidewalk bots slash last-mile parcel emissions and give homebound residents reliable grocery drops.", "Pushing courier vans off residential blocks with electric sidewalk bots makes streets quieter and safer."),
        ("Sidewalk bots block narrow ADA curb ramps and privatize public pedestrian walkways for corporate logistics.", "Tripping hazards around rolling bots crowd seniors and wheelchair users off neighborhood sidewalks."),
        ("City pilots saved van miles in dense grids, though narrow historic curb cuts still complicate deployment.", "Municipal hearings weighed lower van congestion against curb accessibility rules without a final vote."),
    ),
    (
        "small modular nuclear reactors near industrial parks",
        ("Colocating SMRs next to chemical plants supplies reliable zero-carbon process heat around the clock.", "Factory-built modular reactors bring steady baseload power without sprawling transmission lines."),
        ("Decommissioning cost overruns make small modular reactors slower to deploy than grid batteries.", "Siting nuclear cores near regional water intakes complicates local emergency planning unnecessarily."),
        ("Engineers note SMR steam matches industrial heat grades, while economists debate capital costs vs. storage.", "Could someone share empirical levelized cost benchmarks comparing 300 MW SMR units against pumped hydro?"),
    ),
    (
        "downtown congestion pricing tolls",
        ("Peak congestion tolls funded twenty new electric bus lines while speeding crosstown ambulance response.", "Charging peak commuters entering central grids improves freight deliveries and air quality."),
        ("Flat cordon tolls penalize night-shift workers whose suburban transit buses barely run after dusk.", "Small storefronts lose discretionary shoppers whenever downtown cordon tolls take effect."),
        ("Traffic meters showed 16% lower midday volume during trials, though retail spending varied across blocks.", "The transit authority released toll revenue forecasts alongside low-income rebate drafts for public comment."),
    ),
    (
        "open-weights clinical triage models",
        ("Inspectable open weights let rural clinics audit local bias without shipping patient charts to third parties.", "Open clinical checkpoints accelerate independent peer validation across diverse regional hospitals."),
        ("Releasing unguarded clinical weights enables attackers to strip guardrails and automate harmful advice.", "Without centralized post-market patching, open clinical forks drift into outdated dosing guidelines."),
        ("Hospital CIOs value local privacy under open weights, even as regulators examine fine-tuning liability rules.", "Working groups are comparing open-weight auditability against hosted API safety governance."),
    ),
    (
        "four-day compressed corporate workweeks",
        ("Shorter workweeks raised focused engineering output while cutting office HVAC energy bills by a fifth.", "Giving teams Friday recovery reduced annual attrition without slowing incident SLAs."),
        ("Compressing five days into ten-hour shifts leaves working parents scrambling for evening childcare.", "Global client desks suffer when half the engineering team goes offline every Friday morning."),
        ("Pilot software groups maintained quarterly output, while customer support stayed on staggered five-day shifts.", "HR survey feedback was split depending on whether employees preferred longer weekdays or five shorter ones."),
    ),
    (
        "right-to-repair diagnostics mandates",
        ("Publishing schematics and calibration tools extends hardware lifespans and keeps heavy metals out of landfills.", "Independent repair shops curb OEM parts monopolies whenever diagnostic firmware tools stay accessible."),
        ("Mandating unrestricted diagnostic bypasses exposes battery BMS safety thresholds and risks thermal fires.", "Small electronics makers face heavy overhead stocking legacy parts kits for ten years."),
        ("Legislative panels weighed e-waste reductions against battery tamper-resistance clauses in Monday's draft.", "Several states adopted schematic access rules for farm equipment while studying medical-device carve-outs."),
    ),
    (
        "deep-sea polymetallic nodule dredging",
        ("Abyssal nodules supply battery nickel without clearing rainforests or relocating inland towns.", "Closing open-pit sulfide mines by harvesting ocean nodules could ease mineral supply bottlenecks."),
        ("Sediment plumes from abyssal crawlers smother fragile corals across thousand-year seafloor habitats.", "Releasing heavy-metal benthic clouds risks long-term contamination of midwater fisheries."),
        ("Oceanographers measured three-kilometer plume dispersion while seabed authorities draft updated harvest limits.", "Environmental baseline cruises and ore processing trials both remain incomplete before next year's meeting."),
    ),
    (
        "universal youth transit passes",
        ("Free student transit cards ease morning school drop-off traffic and build lifelong bus habits.", "Eliminating youth fares saves working families hundreds monthly and supports after-school jobs."),
        ("Zero youth fares cut farebox revenue needed for driver overtime and late suburban frequencies.", "Packed morning school trippers leave paying commuters waiting at mid-route stops."),
        ("Districts measured higher after-school club attendance alongside modest farebox shifts in peer cities.", "Transport staff published youth ridership counts alongside three funding options for the autumn budget."),
    ),
    (
        "algorithmic resume screening software",
        ("Structured rubrics curb human halo bias and surface qualified non-traditional candidates faster.", "Automated skill matching clears hiring backlogs from weeks down to same-day screening feedback."),
        ("Opaque resume models encode pedigree proxies and quietly penalize returning caregivers.", "Applicants spend hours tweaking formatting tricks to pass brittle keyword classifiers."),
        ("New municipal statutes mandate annual bias audits on automated screeners, showing mixed vendor results.", "Recruiting leads weighed faster turnaround times against false negatives in specialized engineering searches."),
    ),
    (
        "mandatory heat-pump retrofits at home sale",
        ("Point-of-sale heat pumps lock in decades of clean space heating and cut summer cooling bills.", "Replacing aging gas furnaces during home turnover steadily winds down leaky methane pipes."),
        ("Upfront heat-pump and 200A panel upgrades add steep closing costs for first-time buyers.", "Drafty brick rowhouses face high winter electricity bills when forced off hydronic boilers."),
        ("Energy analysts compared cold-climate heat-pump curves against panel rebate budgets in today's hearing.", "Housing groups and climate planners debated point-of-sale rules versus voluntary direct-install grants."),
    ),
    (
        "synthetic aviation e-fuel blending quotas",
        ("E-kerosene mandates cut high-altitude contrails while keeping existing widebody jets in service.", "Binding SAF off-take floors finally make green hydrogen and direct air capture bankable."),
        ("Mandatory e-fuel quotas drive up regional ticket prices while siphoning clean power off the grid.", "Competing for waste lipids raises food-oil demand and risks indirect cropland expansion."),
        ("Airline analysts modeled a 4% ticket price impact under 2030 blends depending on electrolyzer scaling.", "Aviation regulators reviewed lifecycle carbon accounting methods for biogenic vs. power-to-liquid fuels."),
    ),
    (
        "minimum urban shade-canopy zoning rules",
        ("Requiring 30% tree canopy cuts peak summer asphalt heat islands by four degrees Celsius.", "Urban canopy beds capture cloudburst stormwater before aging municipal culverts flood."),
        ("Strict per-lot tree rules delay missing-middle fourplex builds on tight city infill parcels.", "Surface tree roots heave concrete sidewalks and raise accessibility repair costs rapidly."),
        ("City foresters mapped street cooling benefits against setback friction on narrow infill lots.", "Planning staff proposed pooling off-site park tree credits when tight lots lack soil volume."),
    ),
)


def _extract_state_text_for_empty(raw_state: Any) -> str:
    if isinstance(raw_state, str):
        s = raw_state.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    parts = [f"{k}: {v}" for k, v in obj.items() if v not in (None, "", [], {})]
                    return "\n".join(parts)
            except json.JSONDecodeError:
                pass
        return s
    return str(raw_state)


def generate_empty_state_stance_and_reformat(
    v2_rows: Sequence[Mapping[str, Any]],
    lang_reason_rows: Sequence[Mapping[str, Any]] = (),
    n_stance_synth: int = 3000,
    n_reformat: int = 18000,
    seed: int = 6404,
) -> list[dict[str, str]]:
    """
    Combines `n_stance_synth` (capped, balanced `1/3:1/3:1/3`), rebalanced real `task209_stance`
    rows from `lang_reason_rows`, and `n_reformat` real unique `v2_rows` reformatted to `state="{}"`.
    """
    rng = random.Random(seed)
    out: list[dict[str, str]] = []
    stance_labels = ("against", "favor", "neutral")

    # 1. Capped synthetic 3-way balanced stance (`state="{}"`)
    per_cls = n_stance_synth // 3
    extra = n_stance_synth - 3 * per_cls
    target_labels = ["against"] * per_cls + ["favor"] * per_cls + ["neutral"] * (per_cls + extra)
    rng.shuffle(target_labels)
    stance_qs = (
        "Determine the author's stance toward the topic below.",
        "Classify whether the post expresses a stance in favor of, against, or neutral toward the topic.",
        "What is the author's position on this issue?",
    )
    for idx, gold_stance in enumerate(target_labels):
        topic, pro_list, con_list, neu_list = _STANCE_TOPICS[idx % len(_STANCE_TOPICS)]
        post = rng.choice(pro_list if gold_stance == "favor" else (con_list if gold_stance == "against" else neu_list))
        perm = list(stance_labels)
        rng.shuffle(perm)
        crit = {ltr: lbl for ltr, lbl in zip(("A", "B", "C"), perm)}
        win = next(ltr for ltr, lbl in crit.items() if lbl == gold_stance)
        instr = f"{rng.choice(stance_qs)}\nTopic: {topic}\nPost: {post}"
        out.append(
            _row(
                f"w6a_stance_{idx:05d}",
                source_family="wave6a_empty_state",
                source="wave6a_stance_3way_balanced",
                workflow="language/stance_balanced_empty",
                state_obj="{}",
                questions={"q1": {"type": "choice", "instructions": instr, "criteria": crit}},
                gold={"q1": _choice_gold(("A", "B", "C"), win)},
            )
        )

    # 2. Rebalance real task209_stance from lang_reason_rows cleanly (`~200` each)
    real_by_cls: dict[str, list[dict[str, str]]] = {"against": [], "favor": [], "neutral": []}
    for idx, r in enumerate(lang_reason_rows):
        if "stance" not in str(r.get("source") or "").lower():
            continue
        qd = _parse_json(r["questions"])
        gd = _parse_json(r["gold"])
        qk = next(iter(qd))
        gs = gd.get(qk, {})
        probs = gs.get("probabilities", {})
        if not isinstance(probs, dict):
            continue
        win = max(probs.items(), key=lambda kv: float(kv[1]))[0]
        lbl_txt = str(qd[qk].get("criteria", {}).get(win, "")).lower()
        if "against" in lbl_txt or "con" in lbl_txt:
            cls = "against"
        elif "favor" in lbl_txt or "pro" in lbl_txt:
            cls = "favor"
        elif "neutral" in lbl_txt or "neither" in lbl_txt:
            cls = "neutral"
        else:
            continue
        real_by_cls[cls].append(
            _row(
                f"w6a_real_stance_{idx:05d}",
                source_family="wave6a_empty_state",
                source="wave6a_task209_stance_balanced",
                workflow="language/stance_balanced_empty",
                state_obj="{}",
                questions={qk: qd[qk]},
                gold={qk: _choice_gold(list(qd[qk]["criteria"].keys()), win)},
            )
        )
    if all(len(real_by_cls[k]) > 0 for k in stance_labels):
        n_real_cap = min(210, max(len(real_by_cls["neutral"]) * 3, 180))
        for k in stance_labels:
            pool = list(real_by_cls[k])
            rng.shuffle(pool)
            picked = pool[:n_real_cap] if len(pool) >= n_real_cap else [pool[i % len(pool)] for i in range(n_real_cap)]
            out.extend(picked)

    # 3. Reformat diverse real v2_rows into state="{}"
    preferred_wfs = (
        "hellaswag", "winogrande", "openbookqa", "qasc", "isarcasm", "snli",
        "vitaminc", "scinli", "temporal-nli", "anli", "perspectrum", "fnc1",
        "tweet_eval/stance", "wanli", "oasst2/humor",
    )
    pref_pool = [r for r in v2_rows if any(pw in str(r.get("workflow") or "").lower() for pw in preferred_wfs)]
    other_pool = [r for r in v2_rows if not any(pw in str(r.get("workflow") or "").lower() for pw in preferred_wfs)]
    rng.shuffle(pref_pool)
    rng.shuffle(other_pool)

    reformatted = 0
    for r in pref_pool + other_pool:
        if reformatted >= n_reformat:
            break
        ctx = _extract_state_text_for_empty(r["state"])
        if not ctx or len(ctx) > 1200 or len(ctx) < 8 or "\"tools\"" in ctx or "\"parameters\"" in ctx:
            continue
        qd = _parse_json(r["questions"])
        gd = _parse_json(r["gold"])
        new_qs: dict[str, Any] = {}
        new_gd: dict[str, Any] = {}
        for qk, qv in qd.items():
            if qk not in gd:
                continue
            qv_copy = dict(qv)
            old_ins = str(qv_copy.get("instructions") or "").strip()
            qv_copy["instructions"] = f"{ctx}\n\n{old_ins}" if old_ins else ctx
            new_qs[qk] = qv_copy
            new_gd[qk] = gd[qk]
        if new_qs:
            out.append(
                _row(
                    f"w6a_empty_ref_{reformatted:05d}",
                    source_family="wave6a_empty_state",
                    source="wave6a_empty_state_reformat",
                    workflow=f"empty_state/{r.get('workflow', 'general')}",
                    state_obj="{}",
                    questions=new_qs,
                    gold=new_gd,
                )
            )
            reformatted += 1

    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# 5. Length-balanced real OEDILF rhyme/meter pairs (kills BPoMP -20s inversion)
# ---------------------------------------------------------------------------

_SHORTER_NON_RHYME_BANK: tuple[str, ...] = (
    "day", "way", "run", "sun", "map", "cup", "red", "top", "hat", "sky",
    "box", "pen", "oak", "fig", "ice", "log", "ram", "net", "jar", "bin",
    "cab", "lid", "fan", "rug", "key", "mud", "fog", "tin", "dot", "orb",
)
_LONGER_NON_RHYME_BANK: tuple[str, ...] = (
    "horizon", "notebook", "calendar", "meadows", "Lantern", "compass", "cabinet",
    "orchard", "blanket", "pavement", "whistle", "morning", "pocket", "cottage",
    "lanterns", "harbors", "baskets", "ribbons", "teapots", "windows", "buckets",
    "mirrors", "villages", "branches", "pebbles", "carpets", "parcels", "signals",
)
_FALLBACK_VERSES: tuple[str, ...] = (
    "Soft lantern light falls on the harbor stone,\nWhere moored sloops rock gently against the tide.\nAcross the square a quiet bell has blown,\nAnd silver mist drifts softly down the side,\nWhile fishermen return with nets wide thrown.",
    "Bright silver frost clings tightly to the pine,\nBeneath a pale moon climbing through the clear.\nLong timber fences mark the meadow line,\nWhile quiet winter settles far and near,\nAnd hearthside embers cast a welcome shine.",
    "Old copper kettles gleam above the hearth,\nAs cedar embers crackle warm and low.\nFresh rosemary scents every narrow path,\nAcross the orchard buried deep in snow,\nWhere winter sleeps away its frosty wrath.",
    "Swift swallows carve clean arcs across the sky,\nAbove the clover bending in the breeze.\nBright river eddies whisper gliding by,\nAnd dapples dance beneath the willow trees,\nWhile distant bells ring softly out on high.",
)
_LINE_END_RE = re.compile(r"^(.+?)([A-Za-z]{2,})([^A-Za-z]*)$")


def _corrupt_rhyme_word(orig_poem: str, line_idx: int, want_shorter_corrupt: bool, rng: random.Random) -> str | None:
    lines = orig_poem.splitlines()
    if len(lines) != 5 or not (0 <= line_idx < 5):
        return None
    m = _LINE_END_RE.match(lines[line_idx])
    if not m:
        return None
    prefix, word, suffix = m.group(1), m.group(2), m.group(3)
    w_low = word.lower()
    w_tail = w_low[-2:]

    def _ok(cand: str) -> bool:
        cl = cand.lower()
        return cl != w_low and cl[-2:] != w_tail and cl[-1:] != w_low[-1:]

    if want_shorter_corrupt:
        cands = [w for w in _SHORTER_NON_RHYME_BANK if len(w) < len(word) and _ok(w)]
        if not cands:
            return None
        sub = rng.choice(cands)
        if word[0].isupper():
            sub = sub.capitalize()
        new_lines = list(lines)
        new_lines[line_idx] = f"{prefix}{sub}{suffix}"
        return "\n".join(new_lines)
    else:
        cands = [w.lower() for w in _LONGER_NON_RHYME_BANK if len(w) > len(word) and _ok(w)]
        if not cands:
            return None
        sub = rng.choice(cands)
        if word[0].isupper():
            sub = sub.capitalize()
        new_lines = list(lines)
        new_lines[line_idx] = f"{prefix}{sub}{suffix}"
        return "\n".join(new_lines)


def generate_length_balanced_rhyme_pairs(
    oedilf_bpomp_rows: Sequence[Mapping[str, Any]] = (),
    n_target: int = 10000,
    seed: int = 6505,
) -> list[dict[str, str]]:
    """
    Builds length-balanced (`50%` shorter gold / `50%` longer gold) rhyme-breaking pairs
    across lines 0..4 from real unique original limericks (eliminating the length shortcut).
    """
    rng = random.Random(seed)
    poems: list[str] = []
    seen_poems: set[str] = set()
    for r in oedilf_bpomp_rows:
        gd = _parse_json(r["gold"])
        qd = _parse_json(r["questions"])
        qk = next(iter(qd))
        probs = gd.get(qk, {}).get("probabilities", {})
        if not isinstance(probs, dict):
            continue
        win, wp = max(probs.items(), key=lambda kv: float(kv[1]))
        if float(wp) < 0.70:
            continue
        poem = str(qd[qk].get("criteria", {}).get(win) or "").strip()
        if len(poem.splitlines()) == 5 and poem not in seen_poems:
            seen_poems.add(poem)
            poems.append(poem)

    if not poems:
        poems = list(_FALLBACK_VERSES)

    shorter_gold_rows: list[dict[str, str]] = []
    longer_gold_rows: list[dict[str, str]] = []
    instrs = (
        "Which candidate is the original released limerick? Judge rhyme, meter, and linguistic coherence. The original is not defined by subjective human preference.",
        "Which candidate is the original published limerick? Judge rhyme, anapestic meter, and linguistic coherence.",
    )

    pair_idx = 0
    per_side_need = n_target // 2 + 200
    max_attempts = max(n_target * 6, 12000)
    for step in range(max_attempts):
        if len(shorter_gold_rows) >= per_side_need and len(longer_gold_rows) >= per_side_need:
            break
        orig = poems[step % len(poems)]
        want_shorter_corrupt = (step % 2 == 0)  # True => corrupt is shorter => gold is LONGER
        line_order = [0, 1, 2, 3, 4]
        rng.shuffle(line_order)
        bad: str | None = None
        for l_idx in line_order:
            bad = _corrupt_rhyme_word(orig, l_idx, want_shorter_corrupt, rng)
            if bad is not None and bad != orig:
                break
        if bad is None or len(orig) == len(bad):
            continue

        put_first = (pair_idx % 2 == 0)
        crit = {"option_0": orig, "option_1": bad} if put_first else {"option_0": bad, "option_1": orig}
        win = "option_0" if put_first else "option_1"
        row = _row(
            f"w6a_rhyme_{pair_idx:05d}",
            source_family="wave6a_verse_prosody",
            source="wave6a_length_balanced_rhyme",
            workflow="arts_human_taste/limerick_rhyme_balanced",
            state_obj={"form": "limerick", "task": "poetic_craft_preference", "idx": pair_idx},
            questions={"answer": {"type": "choice", "instructions": instrs[pair_idx % len(instrs)], "criteria": crit}},
            gold={"answer": _choice_gold(("option_0", "option_1"), win)},
        )
        pair_idx += 1
        if len(orig) < len(bad):
            shorter_gold_rows.append(row)
        else:
            longer_gold_rows.append(row)

    n_each = min(len(shorter_gold_rows), len(longer_gold_rows), n_target // 2)
    out = shorter_gold_rows[:n_each] + longer_gold_rows[:n_each]
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# 6. Parameterized Long-Context (15K-24K chars, K=36..54) API catalog selection
# ---------------------------------------------------------------------------

_CATALOG_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "ns": "CloudLedger",
        "actions": [
            ("IssueCreditMemo", "Create an invoice credit adjustment memo for an overbilled tenant account.", ("account_id", "invoice_id", "amount_cents", "reason_code"), "Give me a credit memo of {amt} cents on invoice INV-{num} for tenant acct-{tid} due to duplicate meter billing."),
            ("GetInvoicePDF", "Download signed PDF bytes and checksum metadata for an issued monthly statement.", ("invoice_id", "include_line_items"), "Can I pull the signed PDF copy of invoice INV-{num} with full line items included for acct-{tid}?"),
            ("VoidDraftInvoice", "Cancel an unfinalized draft billing statement prior to ledger posting.", ("draft_id", "audit_user"), "Cancel draft invoice DRF-{num} before tonight's lock; operator is billing-lead-{tid}."),
            ("AttachTaxExemption", "Bind a validated state resale exemption certificate to an active organization.", ("org_id", "cert_number", "jurisdiction", "expires_at"), "Attach tax certificate TX-{num} expiring 2028-0{mo}-01 to organization org-{tid}."),
            ("PauseUsageMeter", "Temporarily suspend ingestion billing events for a specific cluster meter stream.", ("meter_id", "pause_reason"), "Freeze meter stream MTR-NODE-{num} on rack {tid} during scheduled firmware burn-in."),
            ("EstimateQuotaCharge", "Calculate prorated mid-cycle charge for increasing seat or GPU quota limits.", ("org_id", "sku_code", "delta_units"), "Calculate prorated charge to add {amt} seats on organization org-{tid} under ticket Q-{num}."),
            ("ListPaymentMandates", "Retrieve active SEPA or ACH direct debit mandates linked to a customer.", ("customer_id", "active_only"), "List active direct debit mandates linked to customer cust-{tid} (ref M-{num})."),
            ("ReconcilePayoutBatch", "Match bank settlement reference totals against marketplace payout ledger rows.", ("batch_id", "bank_trace_no"), "Reconcile settlement batch PAY-{num} against wire trace TR-{tid}09."),
        ],
    },
    {
        "ns": "ClinicalHub",
        "actions": [
            ("BookImagingSlot", "Reserve an outpatient MRI or CT diagnostic imaging window at a partner facility.", ("patient_id", "modality", "facility_code", "slot_iso"), "Book outpatient MRI at facility FAC-{tid} for patient pat-{num} on 2026-1{mo}-04."),
            ("CheckAllergyConflict", "Cross-check a proposed antimicrobial against documented EHR drug allergies.", ("patient_id", "rxnorm_code"), "Check patient pat-{num} chart allergies against RxNorm medication code {tid}18."),
            ("AmendTriageVitals", "Append corrected vital sign observations to an active intake encounter note.", ("encounter_id", "bp_systolic", "bp_diastolic", "spo2_pct"), "Append triage vitals for encounter ENC-{num} (monitor bay {tid}, pulse ox 98%)."),
            ("ReleaseLabPanels", "Authorize completed blood chemistry panel release onto the patient portal.", ("order_id", "signing_clinician"), "Release lab chemistry order LAB-{num} onto portal under clinician id CL-{tid}."),
            ("TransferWardBed", "Reassign an admitted inpatient between telemetry and step-down medical units.", ("encounter_id", "target_unit", "bed_label"), "Reassign encounter ENC-{num} to step-down unit bed SD-{tid}."),
            ("QueryFormularyTier", "Look up insurance formulary coverage tier and prior-auth flags for a medication.", ("plan_id", "ndc_code"), "Look up formulary coverage tier under plan PLN-{tid} for NDC ending {num}."),
        ],
    },
    {
        "ns": "WarehouseNet",
        "actions": [
            ("DispatchAGVTote", "Command an autonomous floor vehicle to move a storage tote to a pack station.", ("tote_barcode", "source_aisle", "pack_station_id"), "Command floor rover to bring tote TT-{num} from aisle B-{tid} to packing bay PK-04."),
            ("AdjustCycleCount", "Submit verified physical inventory discrepancy delta after bin cycle audit.", ("bin_id", "sku", "counted_qty", "auditor_id"), "Submit cycle count delta for bin BIN-{num}: measured {amt} units by auditor AUD-{tid}."),
            ("HoldQuarantineLot", "Place quality hold lock on a supplier lot preventing outbound pick allocation.", ("lot_number", "defect_code"), "Quarantine supplier lot SUP-{num} immediately due to seal tear notice FL-{tid}."),
            ("GenerateHazmatPlacard", "Render DOT ground shipping placard PDF for lithium battery overpack cartons.", ("shipment_id", "un_class", "net_kg"), "Render UN3481 hazmat ground placard for shipment SHP-{num} (dock {tid})."),
            ("SplitSalesOrder", "Divide unpicked backorder SKUs into a secondary fulfillment wave release.", ("order_id", "backorder_skus"), "Split backordered item SKU-{tid} out of sales order SO-{num} into wave two."),
            ("VerifyDockSealTemp", "Query refrigerated loading bay door sensor history during trailer coupling.", ("bay_door_id", "lookback_min"), "Pull bay door REEFER-{tid} temperature trend for work order TMP-{num}."),
        ],
    },
    {
        "ns": "DevOpsForge",
        "actions": [
            ("PromoteCanaryWeight", "Shift ingress traffic percentage onto a validated canary container revision.", ("service_name", "canary_rev", "weight_pct"), "Shift service-{tid} canary revision rev-{num} traffic allocation to 25 percent."),
            ("RotateOIDCSigningKey", "Generate new asymmetric JWT signing keypair while keeping prior kid warm.", ("issuer_id", "grace_hours"), "Rotate OIDC signing key on issuer auth-{tid} keeping 24h overlap (CR-{num})."),
            ("SnapshotReadReplica", "Take consistent point-in-time block storage snapshot of a standby database.", ("cluster_id", "replica_name", "retention_days"), "Take block snapshot of read replica db-{tid}-ro2 under ticket SNP-{num}."),
            ("DrainKubeWorker", "Cordon and evict pods safely ahead of kernel security reboot.", ("cluster_id", "node_name", "grace_sec"), "Cordon and drain Kubernetes worker node-pool-{tid} prior to kernel patch K-{num}."),
            ("PurgeEdgePrefix", "Invalidate CDN cache objects matching a strict path prefix across edge POPs.", ("zone_id", "path_prefix"), "Purge CDN edge prefix /v{mo}/assets/{tid}/ on zone ZN-{num}."),
            ("InspectSecretAudit", "Read access trail events for an HSM-backed KMS encryption key.", ("key_alias", "since_hours"), "Inspect last {mo} hours of decrypt audit entries on KMS alias kms-{tid}-{num}."),
        ],
    },
    {
        "ns": "TreasuryDesk",
        "actions": [
            ("LockFXForward", "Execute a forward foreign-exchange hedge contract for a future settlement date.", ("pair", "notional_usd", "value_date", "desk_id"), "Execute {amt}00 USD EUR/USD forward hedge on desk FX-{tid} (deal DL-{num})."),
            ("VerifySWIFTIBAN", "Validate BIC routing directory checksums and beneficiary IBAN structure.", ("bic_code", "iban"), "Validate beneficiary IBAN DE89{num}0532013{tid} against SWIFT BIC checksum rules."),
            ("ApproveWireRelease", "Submit second checker approval signature on a high-value Fedwire queue item.", ("wire_ref", "approver_token"), "Submit second-checker approval on queued Fedwire FW-{num} using checker token CHK-{tid}."),
            ("ComputeSweepTarget", "Calculate end-of-day zero-balance liquidity sweep transfer across subsidiaries.", ("parent_acct", "target_date"), "Compute EOD zero-balance sweep amounts for parent account HQ-{tid} (batch {num})."),
            ("FlagSanctionsHit", "Open manual compliance hold review on a fuzzy PEP/sanctions name screening alert.", ("alert_id", "analyst_note"), "Escalate sanctions alert ALRT-{num} to manual hold review queue Q-{tid}."),
            ("FetchSOFRCurve", "Retrieve latest published overnight and term SOFR benchmark yield curve points.", ("as_of_date", "tenors"), "Retrieve published SOFR curve rates as of 2026-1{mo}-20 for treasury desk TD-{tid} (run {num})."),
        ],
    },
)

_DISTRACTOR_VERBS = (
    ("Archive", "Archive historical records for"),
    ("Audit", "Audit compliance logs for"),
)


def generate_longctx_tool_catalog_selection(
    n_examples: int = 3200,
    seed: int = 6606,
) -> list[dict[str, str]]:
    """
    Generates unique parameterized long-context (`15K-24K` chars, `36-54` options) multi-turn API
    catalog selection rows with uniform target slot distribution across `0..K-1`.
    """
    rng = random.Random(seed)
    out: list[dict[str, str]] = []
    master_apis: list[tuple[str, dict[str, Any], str, str]] = []
    for grp in _CATALOG_GROUPS:
        ns = grp["ns"]
        for act_name, desc, params, user_uttr in grp["actions"]:
            schema = {
                "name": f"{ns}.{act_name}",
                "description": desc,
                "parameters": {"type": "object", "properties": {p: {"type": "string", "description": f"Input `{p}`"} for p in params}, "required": list(params)},
            }
            master_apis.append((f"{ns}.{act_name}", schema, ns, user_uttr))
            for v_pfx, v_desc in _DISTRACTOR_VERBS:
                sib_name = f"{ns}.{v_pfx}{act_name}"
                sib_schema = {
                    "name": sib_name,
                    "description": f"{v_desc} {act_name} in {ns} (read-only/audit mode).",
                    "parameters": {"type": "object", "properties": {"scope_id": {"type": "string", "description": "Audit scope"}, **{p: {"type": "string", "description": f"Filter `{p}`"} for p in params[:2]}}, "required": ["scope_id"]},
                }
                master_apis.append((sib_name, sib_schema, ns, ""))

    target_candidates = [x for x in master_apis if x[3]]
    for idx in range(n_examples):
        k_opts = rng.randint(36, 54)
        tgt_name, tgt_schema, tgt_ns, uttr_tpl = target_candidates[idx % len(target_candidates)]
        distractors = [x for x in master_apis if x[0] != tgt_name]
        same_ns = [x for x in distractors if x[2] == tgt_ns]
        other_ns = [x for x in distractors if x[2] != tgt_ns]
        rng.shuffle(other_ns)
        chosen = [tgt_schema] + [x[1] for x in same_ns] + [x[1] for x in other_ns]
        pad_i = 0
        while len(chosen) < k_opts:
            chosen.append(
                {
                    "name": f"PlatformOps.QuerySubsystemV{pad_i + 1}_{idx % 17}",
                    "description": f"Read-only telemetry endpoint returning diagnostic health counters, queue depth, and circuit status for partition {pad_i + 1}.",
                    "parameters": {"type": "object", "properties": {"partition_id": {"type": "string", "description": "Subsystem partition key"}, "window_sec": {"type": "integer", "description": "Metric interval"}}, "required": ["partition_id"]},
                }
            )
            pad_i += 1
        catalog = chosen[:k_opts]
        rng.shuffle(catalog)
        opt_keys = [f"option_{k}" for k in range(k_opts)]
        crit = {f"option_{k}": c["name"] for k, c in enumerate(catalog)}
        win_key = next(f"option_{k}" for k, c in enumerate(catalog) if c["name"] == tgt_name)
        uttr = uttr_tpl.format(num=1000 + rng.randint(0, 8999), tid=10 + rng.randint(0, 89), amt=rng.randint(15, 95), mo=rng.randint(1, 2))
        state_obj = {
            "dialogue_prefix": [
                {"role": "system", "content": f"Operator console connected to {tgt_ns} workspace (session #{idx:05d})."},
                {"role": "user", "content": "Verify production auth tokens and catalog endpoints before issuing commands."},
                {"role": "assistant", "content": f"Session authenticated; {k_opts} {tgt_ns}/platform endpoints available."},
                {"role": "user", "content": uttr},
            ],
            "published_api_catalog": catalog,
        }
        out.append(
            _row(
                f"w6a_apicat_{idx:05d}",
                source_family="wave6a_longctx_api",
                source="wave6a_longctx_tool_catalog",
                workflow="tools_automation/longctx_api_catalog",
                state_obj=state_obj,
                questions={
                    "tool": {
                        "type": "choice",
                        "instructions": "Select the single API tool to invoke for the dialogue prefix in state. Use the published catalog in state. Do not infer arguments or use the current/future API result.",
                        "criteria": crit,
                    }
                },
                gold={"tool": _choice_gold(opt_keys, win_key)},
            )
        )
    return out
