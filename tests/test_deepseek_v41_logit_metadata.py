import json,sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import deepseek_v41_compare_logits as logits
def make(tmp_path,meta,data=b''):
 p=tmp_path/'logits.bin';p.write_bytes(data);Path(str(p)+'.json').write_text(json.dumps(meta));return p
@pytest.mark.parametrize('rows,vocabulary',[(1,1),(2,3),(3,4)])
def test_valid_native_float32_is_readonly_and_metadata_preserved(tmp_path,rows,vocabulary):
 data=np.arange(rows*vocabulary,dtype=np.float32).reshape(rows,vocabulary)
 meta={'dtype':'float32-native','rows':rows,'vocabulary':vocabulary,'positions':[{'position':i} for i in range(rows)],'extra':'preserve'}
 p=make(tmp_path,meta,data.tobytes());before=Path(str(p)+'.json').read_bytes();returned,mapped=logits.read(p)
 assert returned==meta and isinstance(mapped,np.memmap) and mapped.shape==(rows,vocabulary) and mapped.dtype==np.float32 and not mapped.flags.writeable
 np.testing.assert_array_equal(mapped,data);assert Path(str(p)+'.json').read_bytes()==before and p.read_bytes()==data.tobytes()
@pytest.mark.parametrize('field',['rows','vocabulary'])
@pytest.mark.parametrize('value',[True,False,0,-1,1.,'1',None,[1]])
def test_dimensions_are_positive_nonboolean_json_integers(tmp_path,monkeypatch,field,value):
 meta={'dtype':'float32-native','rows':1,'vocabulary':1};meta[field]=value;p=make(tmp_path,meta,b'\0'*4)
 monkeypatch.setattr(logits.np,'memmap',lambda *a,**kw:pytest.fail('invalid metadata reached memmap'))
 with pytest.raises(ValueError):logits.read(p)
@pytest.mark.parametrize('dtype',['float32','float64',None,0])
def test_dtype_contract_is_exact(tmp_path,monkeypatch,dtype):
 p=make(tmp_path,{'dtype':dtype,'rows':1,'vocabulary':1},b'\0'*4)
 monkeypatch.setattr(logits.np,'memmap',lambda *a,**kw:pytest.fail('invalid dtype reached memmap'))
 with pytest.raises(ValueError):logits.read(p)
@pytest.mark.parametrize('meta',[None,[],{}, {'dtype':'float32-native'}, {'dtype':'float32-native','rows':1}, {'dtype':'float32-native','vocabulary':1}])
def test_malformed_metadata_is_valueerror(tmp_path,monkeypatch,meta):
 p=make(tmp_path,meta,b'\0'*4);monkeypatch.setattr(logits.np,'memmap',lambda *a,**kw:pytest.fail('malformed metadata reached memmap'))
 with pytest.raises(ValueError):logits.read(p)
@pytest.mark.parametrize('size',[0,4,20,28])
def test_exact_file_size_is_checked_before_mapping(tmp_path,monkeypatch,size):
 p=make(tmp_path,{'dtype':'float32-native','rows':2,'vocabulary':3},b'\0'*size)
 monkeypatch.setattr(logits.np,'memmap',lambda *a,**kw:pytest.fail('wrong file size reached memmap'))
 with pytest.raises(ValueError):logits.read(p)
@pytest.mark.parametrize('rows,vocabulary',[(2**62,4),(2**63,2),(2**100,2**100)])
def test_shape_product_cannot_wrap_to_small_file_size(tmp_path,monkeypatch,rows,vocabulary):
 p=make(tmp_path,{'dtype':'float32-native','rows':rows,'vocabulary':vocabulary})
 monkeypatch.setattr(logits.np,'memmap',lambda *a,**kw:pytest.fail('overflowed shape reached memmap'))
 with pytest.raises(ValueError):logits.read(p)
@pytest.mark.parametrize('missing',['data','metadata'])
def test_missing_files_keep_their_oserror(tmp_path,missing):
 p=make(tmp_path,{'dtype':'float32-native','rows':1,'vocabulary':1},b'\0'*4)
 (p if missing=='data' else Path(str(p)+'.json')).unlink()
 with pytest.raises(FileNotFoundError):logits.read(p)
