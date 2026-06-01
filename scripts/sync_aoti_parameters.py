#!/usr/bin/env python3
import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
MAP_FILE = REPO_ROOT / "scripts/aoti_material_map.json"


def env_path(name: str) -> Path | None:
    value = os.getenv(name, "").strip()
    return Path(value).expanduser() if value else None


def default_case_dir() -> Path:
    return Path.cwd()


def default_aoti_root() -> Path | None:
    explicit = env_path("AOTI_ROOT")
    if explicit is not None:
        return explicit
    inx = env_path("AOTI_INX")
    if inx is not None:
        return inx.parent.parent
    return Path("/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output")


def default_input_path(kind: str) -> Path:
    root = default_aoti_root()
    if kind == "inx":
        return env_path("AOTI_INX") or env_path("INX") or root / "inputData/AOTI.INX"
    if kind == "edb":
        return env_path("AOTI_EDB") or root / "inputData/projectdatabase.edb"
    if kind == "treeList":
        return env_path("AOTI_TREE_LIST") or root / "vegetation/static/AOTI8-5.5_TreeList.ListX"
    if kind == "vegList":
        return env_path("AOTI_VEG_LIST") or env_path("VEG_LIST") or root / "vegetation/static"
    raise ValueError(f"Unknown input kind: {kind}")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def tag_body(text: str, tag: str) -> str:
    m = re.search(fr"<{tag}[^>]*>(.*?)</{tag}>", text, flags=re.S)
    return m.group(1) if m else ""


def matrix_counter(text: str, tag: str) -> Counter:
    body = tag_body(text, tag)
    vals = re.findall(r"[A-Za-z0-9_.-]+", body)
    return Counter(vals)


def first_match(text: str, pattern: str, default: str = "") -> str:
    m = re.search(pattern, text, flags=re.S)
    return m.group(1).strip() if m else default


def extract_plant3d(edb_text: str, plant_id: str) -> dict:
    pid = plant_id.strip()
    block = first_match(
        edb_text, fr"<PLANT3D>\s*<ID>\s*{re.escape(pid)}\s*</ID>(.*?)</PLANT3D>"
    )
    if not block:
        return {}
    albedo = float(first_match(block, r"<Albedo>\s*([0-9.]+)\s*</Albedo>", "0.27"))
    eps = float(first_match(block, r"<Eps>\s*([0-9.]+)\s*</Eps>", "0.96"))
    trans = float(first_match(block, r"<Transmittance>\s*([0-9.]+)\s*</Transmittance>", "0.2"))
    height = float(first_match(block, r"<Height>\s*([0-9.]+)\s*</Height>", "8"))
    lad_block = first_match(block, r"<LAD-Profile[^>]*>(.*?)</LAD-Profile>", "")
    lad_vals = []
    for line in lad_block.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            try:
                lad_vals.append(float(parts[3]))
            except ValueError:
                pass
    non_zero = [v for v in lad_vals if v > 0]
    lad_mean = sum(non_zero) / len(non_zero) if non_zero else 1.0
    lad_max = max(non_zero) if non_zero else lad_mean
    return {
        "id": plant_id,
        "albedo": albedo,
        "emissivity": eps,
        "transmittance": trans,
        "height_m": height,
        "lad_mean_nonzero": lad_mean,
        "lad_max": lad_max,
    }


def extract_tree_list_summary(tree_list_path: Path | None) -> dict:
    if tree_list_path is None or not tree_list_path.exists():
        return {"path": None, "treeCount": 0, "speciesCounts": []}

    text = read_text(tree_list_path)
    ids = [item.strip() for item in re.findall(r"<databaseid>\s*([^<\s]+)\s*</databaseid>", text)]
    counts = Counter(ids)
    return {
        "path": str(tree_list_path.resolve()),
        "treeCount": sum(counts.values()),
        "speciesCounts": counts.most_common(),
    }


def replace_veg_model(text: str, model: str) -> str:
    return re.sub(
        r"(^\s*vegetationModel\s+)([^;]+)(;)",
        rf"\g<1>{model}\g<3>",
        text,
        flags=re.M,
    )


def replace_veg_coeff_value(text: str, key: str, value: float) -> str:
    return re.sub(
        rf"(^\s*{re.escape(key)}\s+{re.escape(key)}\s+\[[^\]]+\]\s+)([0-9.eE+-]+)(;)",
        rf"\g<1>{value:.3f}\g<3>",
        text,
        flags=re.M,
    )


def parse_case_voxel_grid(case_dir: Path) -> tuple:
    """Return nx, ny, nz, dx (uniform voxel size from blockMeshDict)."""
    txt = read_text(case_dir / "system/blockMeshDict")
    nx = int(re.search(r"^\s*xCells\s+(\d+)\s*;", txt, flags=re.M).group(1))
    ny = int(re.search(r"^\s*yCells\s+(\d+)\s*;", txt, flags=re.M).group(1))
    mz = re.search(r"^\s*zCells\s+(\d+)\s*;", txt, flags=re.M)
    if mz:
        nz = int(mz.group(1))
    else:
        # Support layered blockMeshDict that defines zCells0/zCells1/... instead of zCells.
        z_parts = [int(v) for v in re.findall(r"^\s*zCells\d+\s+(\d+)\s*;", txt, flags=re.M)]
        if z_parts:
            nz = sum(z_parts)
        else:
            # Fallback for layered blockMeshDict: each "hex (...)" is one z-layer.
            n_hex = len(re.findall(r"^\s*hex\s*\(", txt, flags=re.M))
            if n_hex <= 0:
                raise ValueError("Cannot parse z cell count from blockMeshDict (zCells/zCells* or hex blocks).")
            nz = n_hex
    x0 = float(re.search(r"xMin\s+([0-9.eE+-]+)", txt).group(1))
    x1 = float(re.search(r"xMax\s+([0-9.eE+-]+)", txt).group(1))
    dx = (x1 - x0) / nx
    return nx, ny, nz, dx


def transport_foam_header(location: str) -> str:
    return (
        "/*--------------------------------*- C++ -*----------------------------------*\\\n"
        "| =========                 |                                                 |\n"
        "| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |\n"
        "|  \\\\    /   O peration     | Version:  2.2.2                                 |\n"
        "|   \\\\  /    A nd           | Web:      www.OpenFOAM.org                      |\n"
        "|    \\\\/     M anipulation  |                                                 |\n"
        "\\*---------------------------------------------------------------------------*/\n"
        "FoamFile\n"
        "{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        "    class       dictionary;\n"
        f'    location    "{location}";\n'
        "    object      transportProperties;\n"
        "}\n"
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n"
        "\n"
    )


def format_material_entry(name: str, mat: dict) -> str:
    return (
        "    {\n"
        f"        name    {name};\n"
        f"        buildingMaterialModel {mat['buildingMaterialModel']};\n"
        f"        rho     {mat['rho']};\n"
        f"        cap     {mat['cap']};\n"
        f"        lambda1    {mat['lambda1']};    //lambda = lambda1 + ws*lambda2\n"
        f"        lambda2    {mat['lambda2']};\n"
        "    }\n"
    )


def sync(
    case_dir: Path,
    inx_path: Path,
    edb_path: Path,
    tree_list_path: Path | None = None,
    veg_list_path: Path | None = None,
    stack_structures_on_ground: bool = False,
) -> None:
    case_dir = case_dir.resolve()
    inx_path = inx_path.resolve()
    edb_path = edb_path.resolve()
    veg_list_path = (veg_list_path.resolve() if veg_list_path is not None else default_input_path("vegList").resolve())
    tree_list_summary = extract_tree_list_summary(tree_list_path.resolve() if tree_list_path is not None else None)

    inx_text = read_text(inx_path)
    edb_text = read_text(edb_path)

    wall_id = first_match(inx_text, r"<BuildingWallMaterial>\s*([^<]+)\s*</BuildingWallMaterial>", "UNKNOWN")
    roof_id = first_match(inx_text, r"<BuildingRoofMaterial>\s*([^<]+)\s*</BuildingRoofMaterial>", "UNKNOWN")

    soil_counts = matrix_counter(inx_text, "ID_soilprofile")
    plant2d_counts = matrix_counter(inx_text, "ID_plants1D")
    plant3d_ids = Counter(re.findall(r"<plantID>\s*([^<]+)\s*</plantID>", inx_text))
    plant3d_id = plant3d_ids.most_common(1)[0][0].strip() if plant3d_ids else "00MG35"

    plant = extract_plant3d(edb_text, plant3d_id)
    if not plant:
        plant = {
            "id": plant3d_id,
            "albedo": 0.27,
            "emissivity": 0.96,
            "transmittance": 0.2,
            "height_m": 8.0,
            "lad_mean_nonzero": 1.0,
            "lad_max": 1.0,
        }

    height = max(0.5, plant["height_m"])
    trans = min(max(plant["transmittance"], 1e-4), 0.9999)
    kc = -math.log(trans) / height
    kc = min(max(kc, 0.05), 2.0)

    veg_path = case_dir / "constant/air/vegetationProperties"
    if veg_path.exists():
        veg_txt = read_text(veg_path)
        veg_txt = replace_veg_model(veg_txt, "simplifiedVegetation")
        veg_txt = replace_veg_coeff_value(veg_txt, "H", height)
        veg_txt = replace_veg_coeff_value(veg_txt, "kc", kc)
        veg_path.write_text(veg_txt, encoding="utf-8")

    setf_path = case_dir / "system/air/setFieldsDict"
    lad_target = min(max(plant["lad_mean_nonzero"], 0.1), plant["lad_max"])
    if setf_path.exists():
        setf_txt = read_text(setf_path)
        setf_txt = re.sub(
            r"(defaultFieldValues\s*\(\s*volScalarFieldValue\s+LAD\s+)([0-9.]+)",
            r"\g<1>0",
            setf_txt,
            count=1,
            flags=re.S,
        )
        setf_txt = re.sub(
            r"(zone\s+trees\s*;\s*fieldValues\s*\(\s*volScalarFieldValue\s+LAD\s+)([0-9.]+)",
            rf"\g<1>{lad_target:.3f}",
            setf_txt,
            count=1,
            flags=re.S,
        )
        setf_path.write_text(setf_txt, encoding="utf-8")

    bldg_tp = case_dir / "constant/buildings/transportProperties"
    gnd_tp = case_dir / "constant/ground/transportProperties"
    mapping = json.loads(read_text(MAP_FILE))
    wall_mat = mapping["buildingWall"].get(wall_id.strip(), mapping["buildingWall"]["default"])
    roof_mat = mapping["buildingRoof"].get(roof_id.strip(), mapping["buildingRoof"]["default"])
    dominant_soil = (
        soil_counts.most_common(2)[1][0]
        if soil_counts and soil_counts.most_common(1)[0][0] == "000000"
        else soil_counts.most_common(1)[0][0]
    )
    ground_mat = mapping["groundSoil"].get(dominant_soil, mapping["groundSoil"]["default"])

    SCRIPTS = REPO_ROOT / "scripts"
    sys.path.insert(0, str(SCRIPTS))
    import aoti_solid_zoning as asz  # noqa: E402

    vsr = asz.load_voxel_split_module(REPO_ROOT)
    nx, ny, nz, dx = parse_case_voxel_grid(case_dir)
    res = dx
    mirror_y = True
    ground_layers = 1
    crown_r = 0
    # Keep vegetation voxel height lower than legacy setup while avoiding empty vegetation zone.
    crown_h = 2
    z_top_mode = "value"
    veg_list = str(veg_list_path)

    bld, gnd, _ztop, soil_coarse = asz.compute_voxel_region_sets(
        vsr,
        inx_path,
        veg_list,
        nx,
        ny,
        nz,
        res,
        res,
        res,
        4.0,
        4.0,
        4.0,
        mirror_y,
        ground_layers,
        crown_r,
        crown_h,
        z_top_mode,
        stack_structures_on_ground,
    )
    ground_k_base = 0
    fallback_soil = asz.dominant_non_placeholder_soil(soil_counts)
    g_addr = case_dir / "constant/ground/polyMesh/cellRegionAddressing"
    if g_addr.exists() or (g_addr.parent / (g_addr.name + ".gz")).exists():
        g_labels = asz.read_label_list(g_addr)
        used_soils = asz.soil_ids_for_region_addressing(
            g_labels, nx, ny, ground_layers, ground_k_base, soil_coarse, fallback_soil
        )
    else:
        used_soils = asz.soil_ids_on_ground_cells(
            gnd, nx, ny, ground_layers, ground_k_base, soil_coarse, fallback_soil
        )

    note_b = (
        f"// AOTI sync (multi solid): BuildingWallMaterial={wall_id}, BuildingRoofMaterial={roof_id}\n"
        f"// cellZones: buildings_wall, buildings_roof (assign_solid_material_zones.py)\n"
        f"// AOTI sync: dominantSoilProfiles={soil_counts.most_common(4)}\n"
    )
    note_g = (
        f"// AOTI sync (multi solid): soil IDs on ground cells={used_soils}\n"
        f"// cellZones: ground_soil_* (assign_solid_material_zones.py)\n"
        f"// AOTI sync: dominantSoilProfiles={soil_counts.most_common(4)}\n"
    )
    b_body = format_material_entry("buildings_wall", wall_mat) + format_material_entry(
        "buildings_roof", roof_mat
    )
    bldg_tp.write_text(
        transport_foam_header("constant/buildings") + note_b + "buildingMaterials\n(\n" + b_body + ");\n\n// ************************************************************************* //\n",
        encoding="utf-8",
    )

    g_parts = []
    for sid in used_soils:
        mat = mapping["groundSoil"].get(sid, mapping["groundSoil"]["default"])
        g_parts.append(format_material_entry(f"ground_soil_{sid}", mat))
    gnd_tp.write_text(
        transport_foam_header("constant/ground") + note_g + "buildingMaterials\n(\n" + "".join(g_parts) + ");\n\n// ************************************************************************* //\n",
        encoding="utf-8",
    )

    out = {
        "source": {
            "inx": str(inx_path),
            "edb": str(edb_path),
            "treeList": tree_list_summary["path"],
            "vegList": str(veg_list_path),
        },
        "building": {
            "wallMaterialId": wall_id,
            "roofMaterialId": roof_id,
            "mappedWall": wall_mat,
            "mappedRoof": roof_mat,
        },
        "vegetation": {
            "plants2D": plant2d_counts.most_common(),
            "plants3D": plant3d_ids.most_common(),
            "treeList": tree_list_summary,
            "selectedPlant": plant,
            "derived": {"H": round(height, 3), "kc": round(kc, 3), "LAD_init": round(lad_target, 3)},
        },
        "surface": {
            "soilProfileCounts": soil_counts.most_common(),
            "dominantSoilIdForGround": dominant_soil,
            "mappedPropertiesSingleRegion": ground_mat,
            "soilIdsUsedOnGround": used_soils,
        },
    }
    (case_dir / "constant/aoti_parameter_sync.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=True), encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sync AOTI parameters into OpenFOAM case")
    ap.add_argument(
        "--case",
        type=Path,
        default=default_case_dir(),
        help="Target case directory (default: current working directory)",
    )
    ap.add_argument("--inx", type=Path, default=default_input_path("inx"))
    ap.add_argument("--edb", type=Path, default=default_input_path("edb"))
    ap.add_argument("--treeList", type=Path, default=default_input_path("treeList"))
    ap.add_argument("--vegList", type=Path, default=default_input_path("vegList"))
    ap.add_argument(
        "--stackStructuresOnGround",
        action="store_true",
        help="Place buildings/vegetation above groundLayers thickness.",
    )
    args = ap.parse_args()
    sync(
        args.case,
        args.inx,
        args.edb,
        tree_list_path=args.treeList,
        veg_list_path=args.vegList,
        stack_structures_on_ground=args.stackStructuresOnGround,
    )
