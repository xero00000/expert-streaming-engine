import copy,json
from pathlib import Path
import pytest
from tools.hardware_profile import HardwareProfileError,build_hardware_profile,validate_hardware_profile,load_hardware_profile,hardware_fingerprint

def valid():return build_hardware_profile({'cpu':{'cores':2},'gpus':[]},{'test':{'status':'measured'}},benchmark_source={'source':'unit'})

@pytest.mark.parametrize('root',[None,[],[{}],0,True,'profile'])
def test_direct_validation_normalizes_invalid_root_errors(root):
 with pytest.raises(HardwareProfileError):validate_hardware_profile(root)

@pytest.mark.parametrize('schema',[True,False,1.,'1',None,0,2])
def test_schema_is_exact_integer_version_not_bool_or_float(schema):
 p=valid();p['schema_version']=schema;before=copy.deepcopy(p)
 with pytest.raises(HardwareProfileError):validate_hardware_profile(p)
 assert p==before

@pytest.mark.parametrize('payload',[b'\xff',b'{"schema_version":1,"label":"\x80"}',b'\xc3\x28'])
def test_invalid_utf8_is_wrapped_with_original_cause(tmp_path,payload):
 p=tmp_path/'profile.json';p.write_bytes(payload)
 with pytest.raises(HardwareProfileError) as error:load_hardware_profile(p)
 assert isinstance(error.value.__cause__,UnicodeError) and p.read_bytes()==payload

def test_valid_profile_and_existing_error_contracts_remain(tmp_path):
 p=tmp_path/'profile.json';v=valid();p.write_text(json.dumps(v));assert load_hardware_profile(p)==v
 p.write_text('{');
 with pytest.raises(HardwareProfileError):load_hardware_profile(p)
 p.unlink()
 with pytest.raises(HardwareProfileError):load_hardware_profile(p)
