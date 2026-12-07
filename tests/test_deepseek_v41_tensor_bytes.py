import copy,sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import deepseek_v41_package as package
@pytest.mark.parametrize('shape,kind,expected',[([3],0,12),([32],2,18),([32,2],2,36),((32,3),2,54),(np.array([32,2],dtype=np.int64),2,36),([2**63,2],0,2**66),([np.uint64(2**64-1),np.uint64(2)],0,(2**64-1)*8)])
def test_valid_geometry_exact_sizes_and_numpy_indices(shape,kind,expected):
 record={'shape':shape,'type_id':kind,'note':'preserve'};before=copy.deepcopy(record)
 assert type(package.tensor_bytes(record)) is int and package.tensor_bytes(record)==expected
 np.testing.assert_equal(record,before)
@pytest.mark.parametrize('shape',[[],[0],[-1],[True],[1.5],['32'],[32,False],[32,2.0],np.array(32),np.ones((1,1),dtype=np.int64),'32',{0:32},[1]*5,None])
def test_invalid_geometry_raises_valueerror(shape):
 with pytest.raises(ValueError):package.tensor_bytes({'shape':shape,'type_id':0})
@pytest.mark.parametrize('kind',[True,False,0.,'0',None,-1,999])
def test_type_id_is_a_nonboolean_integer_known_to_gguf(kind):
 with pytest.raises(ValueError):package.tensor_bytes({'shape':[32],'type_id':kind})
@pytest.mark.parametrize('record',[None,[],{}, {'type_id':0},{'shape':[32]}])
def test_malformed_records_raise_valueerror(record):
 with pytest.raises(ValueError):package.tensor_bytes(record)
def test_quantized_row_divisibility_is_enforced():
 with pytest.raises(ValueError):package.tensor_bytes({'shape':[33,2],'type_id':2})
def test_divisibility_validation_survives_optimized_python():
 import subprocess,os
 script="import deepseek_v41_package as p\ntry:p.tensor_bytes({'shape':[33],'type_id':2})\nexcept ValueError:pass\nelse:raise RuntimeError('invalid quantized row accepted under -O')"
 env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'tools')+os.pathsep+os.environ.get('PYTHONPATH',''),PYTHONDONTWRITEBYTECODE='1')
 r=subprocess.run([sys.executable,'-O','-c',script],env=env,capture_output=True,text=True,timeout=10);assert r.returncode==0,r.stdout+r.stderr

def test_mapping_records_and_numpy_type_ids_remain_supported():
 from types import MappingProxyType
 for kind in (np.int64(0),np.uint64(0)):
  assert package.tensor_bytes(MappingProxyType({'shape':[3],'type_id':kind}))==12


@pytest.mark.parametrize('keys',[None,lambda:[]])
def test_keys_attribute_does_not_make_an_object_a_mapping(keys):
 from types import SimpleNamespace
 with pytest.raises(ValueError):package.tensor_bytes(SimpleNamespace(keys=keys))
