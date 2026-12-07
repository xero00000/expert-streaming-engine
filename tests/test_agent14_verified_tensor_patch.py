import sys,array
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import deepseek_v41_dense_repair as repair
@pytest.mark.parametrize('offset,payload',[(2,b'ABC'),(np.uint64(2),bytearray(b'ABC')),(2,memoryview(b'ABC')),(2,memoryview(array.array('I',[1]))),(2,memoryview(np.arange(4,dtype=np.uint8).reshape(2,2)))])
def test_valid_buffers_preserve_outside_extent_and_replay(tmp_path,offset,payload):
 p=tmp_path/'tensor';original=b'0123456789';p.write_bytes(original);raw=memoryview(payload).tobytes()
 assert repair.patch_tensor(p,offset,payload) is None
 assert p.read_bytes()==original[:2]+raw+original[2+len(raw):]
 repair.patch_tensor(p,offset,payload);assert p.read_bytes()==original[:2]+raw+original[2+len(raw):]
@pytest.mark.parametrize('offset',[-1,True,False,1.,'1',None,np.uint64(2**64-1)])
def test_invalid_offsets_do_not_open_writable_file(tmp_path,offset):
 p=tmp_path/'tensor';p.write_bytes(b'0123456789');original=Path.open
 def opened(path,mode='r',*a,**kw):
  assert mode not in ('r+b','rb+','wb','w+b'),'invalid offset reached writable open';return original(path,mode,*a,**kw)
 with patch.object(Path,'open',new=opened):
  with pytest.raises(ValueError):repair.patch_tensor(p,offset,b'x')
 assert p.read_bytes()==b'0123456789'
@pytest.mark.parametrize('payload',['bad',[1,2],7,None,memoryview(b'abcdef')[::2]])
def test_invalid_buffers_are_valueerrors_and_preserve_file(tmp_path,payload):
 p=tmp_path/'tensor';p.write_bytes(b'0123456789')
 with pytest.raises(ValueError):repair.patch_tensor(p,2,payload)
 assert p.read_bytes()==b'0123456789'
@pytest.mark.parametrize('offset,payload',[(9,b'xx'),(11,b''),(2**63,b'x')])
def test_extent_validation_preserves_file(tmp_path,offset,payload):
 p=tmp_path/'tensor';p.write_bytes(b'0123456789')
 with pytest.raises(ValueError):repair.patch_tensor(p,offset,payload)
 assert p.read_bytes()==b'0123456789'
def test_empty_at_eof_is_valid(tmp_path):
 p=tmp_path/'tensor';p.write_bytes(b'abc');repair.patch_tensor(p,3,b'');assert p.read_bytes()==b'abc'
def test_positive_short_writes_are_completed_before_fsync(tmp_path):
 p=tmp_path/'tensor';p.write_bytes(b'0123456789');original=Path.open;calls=[]
 class Short:
  def __init__(self,stream):self.stream=stream
  def __enter__(self):return self
  def __exit__(self,*a):self.stream.close()
  def __getattr__(self,k):return getattr(self.stream,k)
  def write(self,data):calls.append(len(data));return self.stream.write(data[:2])
 def opened(path,mode='r',*a,**kw):
  stream=original(path,mode,*a,**kw);return Short(stream) if mode in ('r+b','rb+') else stream
 with patch.object(Path,'open',new=opened):repair.patch_tensor(p,2,b'ABCDEF')
 assert calls==[6,4,2] and p.read_bytes()==b'01ABCDEF89'
@pytest.mark.parametrize('count',[0,None,-1,99])
def test_invalid_write_progress_is_oserror(tmp_path,count):
 p=tmp_path/'tensor';p.write_bytes(b'0123456789');original=Path.open
 class Bad:
  def __init__(self,s):self.s=s
  def __enter__(self):return self
  def __exit__(self,*a):self.s.close()
  def __getattr__(self,k):return getattr(self.s,k)
  def write(self,data):return count
 def opened(path,mode='r',*a,**kw):
  stream=original(path,mode,*a,**kw);return Bad(stream) if mode in ('r+b','rb+') else stream
 with patch.object(Path,'open',new=opened):
  with pytest.raises(OSError):repair.patch_tensor(p,2,b'XYZ')
def test_fsync_failure_propagates(tmp_path):
 p=tmp_path/'tensor';p.write_bytes(b'0123456789')
 with patch.object(repair.os,'fsync',side_effect=OSError('fsync failed')):
  with pytest.raises(OSError):repair.patch_tensor(p,2,b'XYZ')
def test_verification_mismatch_is_oserror(tmp_path):
 p=tmp_path/'tensor';p.write_bytes(b'0123456789');original=Path.open
 class Wrong:
  def __init__(self,s):self.s=s
  def __enter__(self):return self
  def __exit__(self,*a):self.s.close()
  def __getattr__(self,k):return getattr(self.s,k)
  def read(self,n):return b'!'*n
 def opened(path,mode='r',*a,**kw):
  stream=original(path,mode,*a,**kw);return Wrong(stream) if mode=='rb' else stream
 with patch.object(Path,'open',new=opened):
  with pytest.raises(OSError):repair.patch_tensor(p,2,b'XYZ')
def test_missing_file_keeps_oserror(tmp_path):
 with pytest.raises(FileNotFoundError):repair.patch_tensor(tmp_path/'missing',0,b'x')
