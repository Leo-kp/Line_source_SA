import pyvista as pv
import ogstools as ot
from functions_s import save_combined_mesh
from meshing import create_rectangle_frac_mesh_v3



def mesh_gen(MSH_FILE=None,MESH_DIR=None,geom_data:dir=None,factors:dir=None)-> None :
    if MSH_FILE is None:
        print('Input mesh file dir.msh')
    L=factors.get('L',1.0)
    thickness=geom_data.get("h",1.0)
    r_well=geom_data.get("r_well",1.0)

    create_rectangle_frac_mesh_v3(
        MSH_FILE,
        radius= 100.0,
        height= thickness,
        mesh_size= thickness/4.0,
        center_z=-40.6,
        r_well = r_well,
        length = L,
        refine_well = thickness/20.0,  # Element size at the well
        refine_frac = thickness/30.0   # Element size along the fracture
    ) 

    meshes = ot.Meshes.from_gmsh(MSH_FILE, log=False)
    for name, mesh in meshes.items():
        vtu_path = (MESH_DIR / f"rectangle_{name}.vtu").as_posix()
        pv.save_meshio(vtu_path, mesh)
        # print(f"Saved {vtu_path}") #hiding in multiple mesh generating evaluaiton, also from function_S

    combined_vtu = (MESH_DIR / "combined_fracture_mesh.vtu").as_posix()
    save_combined_mesh(MSH_FILE, combined_vtu)

#-------------manual debug-----------

if __name__=="__main__":
    from pathlib import Path
    print("phase 1")
    cwd= Path.cwd()
    factors = {'L': 5.0}
    geom_data= {
        "h": 0.7,
        "r_well": 0.038}
    print("phase 1 end")
    print("phase 2")
    MESH_DIR = cwd/"_out_t/mesh"
    MSH_FILE = MESH_DIR /"symmetric_cylinder_3D.msh"
    print("phase 2 end")
    mesh_gen(
        MSH_FILE,
        MESH_DIR,
        geom_data,
        factors
    )
    print("fisnih")