import ogstools as ot
import numpy as np
from pathlib import Path

def extract_values(RUN_DIR,coords): 

    pvd_files = list(Path(RUN_DIR).glob("*.pvd"))
    if not pvd_files:
        raise FileNotFoundError(f"No .pvd file found in {RUN_DIR}")
    
    pvd_path = pvd_files[0]
    ms = ot.MeshSeries(pvd_path)

    
    ms_probes=ms.probe(points=coords)
    raw_pressure_array = ms_probes['pressure']
    clean_p = np.squeeze(raw_pressure_array) #or raw_pressure_array()[:,0] taking the one point scalar

    data_bundle = {
        'values': clean_p, 
        'timevalues': np.array(ms.timevalues),
        'metadata': {
            'variable_name': 'pressure',
            'unit': 'Pa',
            'time_unit': 's',
            'coordinates': coords,
            'source_file': str(pvd_path)
        }
    }

    return data_bundle

#------testing and graphing---

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    def graph(iter_list, lab)-> plt.Figure:
        fig, ax= plt.subplots()
        ax.set_ylabel("Pressure / Pa")
        ax.set_xlabel("time / s")
        for bundle, label in zip(iter_list, lab):
            ax.plot(bundle["timevalues"],bundle["values"], label= label)
        plt.title("Pressure and optimisation curves")
        fig.legend()
        plt.show()
        return fig

    RUND_DIR = Path.cwd()
    y=-40.6
    r_st=[0.038,    0.04,   0.042] 
    coords = [np.array([[coord, y, 1e-18]]) for coord in r_st]
    labels= [f"OGS: r={label:>5.3f}, y={y}" for label in r_st]

    #print(f'coords {coords}\nlabels: {labels}')

    bundle= []
    bundle = [extract_values(RUND_DIR, coord) for coord in coords]

    fig=graph(bundle, labels)
    #fig.savefig('test_probing.png')
