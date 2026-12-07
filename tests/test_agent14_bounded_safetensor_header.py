import json,struct,sys
from pathlib import Path
from unittest.mock import patch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import deepseek_v41_package as package
@pytest.mark.parametrize('header',[{}, {'__metadata__':{'note':'é'}}, {'x':{'dtype':'U8','shape':[4],'data_offsets':[0,4]}}])
def test_valid_header_returns_original_object_and_payload_base(tmp_path,header):
 raw=json.dumps(header,ensure_ascii=False).encode()+b'   ';p=tmp_path/'tensor';data=struct.pack('<Q',len(raw))+raw+b'BODY';p.write_bytes(data)
 assert package.safetensor_header(p)==(header,len(raw)+8) and package.safetensor_header(str(p))==(header,len(raw)+8)
 assert p.read_bytes()==data
@pytest.mark.parametrize('raw',[b'',b'\0',b'\0'*7])
def test_short_prefix_is_valueerror(tmp_path,raw):
 p=tmp_path/'tensor';p.write_bytes(raw)
 with pytest.raises(ValueError):package.safetensor_header(p)
@pytest.mark.parametrize('size',[0,32<<20,(32<<20)+1,2**64-1])
def test_invalid_length_rejected_before_body_read(size):
 class Stream:
  def __enter__(self):return self
  def __exit__(self,*args):pass
  def read(self,n):
   assert n==8,'invalid size reached body read';return struct.pack('<Q',size)
 with patch.object(Path,'open',return_value=Stream()):
  with pytest.raises(ValueError):package.safetensor_header(Path('unused'))
@pytest.mark.parametrize('raw',[b'{',b'[]',b'null',b'true',b'42',b'"text"',b'\xff',b'{"x":1,"x":2}',b'{"x":{"dtype":"U8","dtype":"F32"}}'])
def test_invalid_json_objects_and_duplicate_keys_are_valueerrors(tmp_path,raw):
 p=tmp_path/'tensor';p.write_bytes(struct.pack('<Q',len(raw))+raw)
 with pytest.raises(ValueError):package.safetensor_header(p)
def test_short_declared_header_is_valueerror(tmp_path):
 p=tmp_path/'tensor';p.write_bytes(struct.pack('<Q',12)+b'{}')
 with pytest.raises(ValueError):package.safetensor_header(p)
def test_missing_file_keeps_oserror(tmp_path):
 with pytest.raises(FileNotFoundError):package.safetensor_header(tmp_path/'missing')
def test_length_check_survives_optimized_python():
 import subprocess,os
 script="from pathlib import Path;from unittest.mock import patch;import io,struct;import deepseek_v41_package as p\ns=io.BytesIO(struct.pack('<Q',2**64-1))\nwith patch.object(Path,'open',return_value=s):\n try:p.safetensor_header(Path('unused'))\n except ValueError:pass\n else:raise RuntimeError('unsafe prefix under -O')"
 r=subprocess.run([sys.executable,'-O','-c',script],env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'tools')+os.pathsep+os.environ.get('PYTHONPATH',''),PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True,timeout=10);assert r.returncode==0,r.stdout+r.stderr
