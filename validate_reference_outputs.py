"""Compare recomputed tables/arrays against the supplied numerical reference.

Record exact equality and also check stated floating-point tolerances. This keeps
cross-hardware last-bit changes distinct from genuinely different experiments.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def compare(output):
    """Require matching schemas, all numeric values and all saved array keys."""
    output=Path(output);csv_checks={};array_checks={};maximum=0.0
    for reference,generated,label in [(HERE/"results",output/"phase1","phase1"),
                                      (HERE/"goal_results",output/"phase2","phase2")]:
        for path in sorted(reference.glob("*.csv")):
            if path.name.startswith("."):continue
            target=generated/path.name;assert target.is_file(),str(target)
            with path.open() as a,target.open() as b:
                left=list(csv.reader(a));right=list(csv.reader(b))
            assert len(left)==len(right) and left[0]==right[0],path.name
            for i,(ar,br) in enumerate(zip(left[1:],right[1:]),1):
                assert len(ar)==len(br)
                for av,bv in zip(ar,br):
                    try:af,bf=float(av),float(bv)
                    except ValueError:
                        assert av==bv,(path.name,i,av,bv);continue
                    assert np.isclose(af,bf,rtol=5e-11,atol=3e-12),(path.name,i,av,bv)
            csv_checks[label+"/"+path.name]=dict(passed=True,byte_identical=path.read_bytes()==target.read_bytes())
        for path in sorted(reference.glob("*.npz")):
            if path.name.startswith("."):continue
            target=generated/path.name;assert target.is_file(),str(target)
            with np.load(path,allow_pickle=False) as a,np.load(target,allow_pickle=False) as b:
                assert set(a.files)==set(b.files),path.name
                for key in a.files:
                    av,bv=a[key],b[key]
                    assert av.shape==bv.shape and av.dtype==bv.dtype
                    delta=float(np.max(np.abs(av-bv))) if av.size else 0.0
                    maximum=max(maximum,delta)
                    np.testing.assert_allclose(av,bv,rtol=5e-11,atol=3e-12)
                    array_checks[label+"/"+path.name+"::"+key]=bool(np.array_equal(av,bv))
    result=dict(passed=True,csv_tables_checked=len(csv_checks),
        byte_identical_csv_tables=sum(v["byte_identical"] for v in csv_checks.values()),
        arrays_checked=len(array_checks),exactly_equal_arrays=sum(array_checks.values()),
        maximum_absolute_array_difference=maximum,rtol=5e-11,atol=3e-12,
        csv_checks=csv_checks,non_bit_identical_arrays=[k for k,v in array_checks.items() if not v])
    (output/"REFERENCE_COMPARISON.json").write_text(json.dumps(result,indent=2)+"\n")
    print("SUPPLIED_REFERENCE_COMPARISON_PASSED",json.dumps({k:v for k,v in result.items()
          if k not in {"csv_checks","non_bit_identical_arrays"}}))
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    compare(p.parse_args().output)
