
import ogstools as ot


def replace_prop( model, medium: int, med_propt: list[str], val_propt: float):

    model.replace_medium_property_value(medium, med_propt, val_propt)


def temp_prj(prj_in, prj_out, factors:dict): 

    pdict={}
    pdict['k_0']=factors['km']
    pdict['s_0']=factors['sm']
    pdict['k_1']=factors['kf_1']
    pdict['s_1']=factors['sf_1']

    model = ot.Project(input_file=prj_in,output_file=prj_out)
    medium=[0,1]
    med_propt= ['permeability', 'storage']

    try:
        for m in medium:
            for p in med_propt:
                if p == "permeability":
                 replace_prop(model, m, p, pdict[f'k_{m}'] )

                elif p == "storage":
                 replace_prop(model, m, p, pdict[f's_{m}'] )

                else: print('property not listed')

    except Exception as e:
        print(f"CRITICAL ERROR in PRJ update: {e}")
        raise # Stop the loop if the input file is not correctly updated

    model.write_input()

#-------------manual debug-----------

if __name__=="__main__":

    print("Python manual debugging/testing")

    from pathlib import Path

    cwd= Path.cwd()
    prj_in=cwd/'BH10_20180718_40.6_SA_base.prj'
    prj_out=cwd/'_out_t/BH10_20180718_40.6_SA_base_temp.prj'

    factors= {
       "km": 1e-16,
       "sm": 1e-10,
       "kf_1":1e-14,
       "sf_1":1e-9,
       #"L": 1000
    }

    temp_prj(prj_in, prj_out, factors)

    print("fisnished")