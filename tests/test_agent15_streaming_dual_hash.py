import hashlib,sys,copy,io
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import deepseek_v41_dense_repair as repair

def setup(tmp_path,base=8,extents=((8,4),(1,3))):
 data=b'HEADER!!'+b'0123456789abcdefghijklmnop';p=tmp_path/'tensor';p.write_bytes(data)
 tensors=[{'relative_offset':o,'shape':[n],'type_id':24,'name':str(i)} for i,(o,n) in enumerate(extents)]
 header=(None,None,None,base,None,tensors,None);return p,data,header

def call(p,h):
 with patch.object(repair,'header_parts',return_value=h):return repair.file_hashes(p)

def expected(data,header):
 payload=b''.join(data[header[3]+int(t['relative_offset']):header[3]+int(t['relative_offset'])+t['shape'][0]] for t in sorted(header[5],key=lambda t:t['relative_offset']))
 return hashlib.sha256(data).hexdigest(),hashlib.sha256(payload).hexdigest()
@pytest.mark.parametrize('extents',[(),((0,4),),((8,4),(1,3)),((1,3),(4,2)),((20,4),)])
def test_hashes_include_gaps_header_trailer_but_payload_only_tensors(tmp_path,extents):
 p,data,h=setup(tmp_path,extents=extents);before=copy.deepcopy(h);assert call(p,h)==expected(data,h);assert h==before and p.read_bytes()==data
@pytest.mark.parametrize('field,value',[('base',-1),('base',True),('base',1.5),('base','8'),('base',np.uint64(2**64-1)),('offset',-1),('offset',True),('offset',1.5),('offset','1'),('offset',np.uint64(2**64-1))])
def test_invalid_geometry_is_valueerror_before_payload_reads(tmp_path,field,value):
 p,data,h=setup(tmp_path);h=list(h)
 if field=='base':h[3]=value
 else:h[5][0]['relative_offset']=value
 with pytest.raises(ValueError):call(p,h)
@pytest.mark.parametrize('extents',[((0,4),(3,3)),((0,4),(0,4)),((24,4),)])
def test_overlap_and_truncated_extents_are_rejected(tmp_path,extents):
 p,data,h=setup(tmp_path,extents=extents)
 with pytest.raises(ValueError):call(p,h)
def test_numpy_unsigned_values_are_promoted_before_arithmetic(tmp_path):
 p,data,h=setup(tmp_path);h=list(h);h[3]=np.uint64(8)
 for t in h[5]:t['relative_offset']=np.uint64(t['relative_offset'])
 assert call(p,h)==expected(data,h)
def test_short_positive_reads_complete_without_repeating_bytes(tmp_path):
 p,data,h=setup(tmp_path);original=Path.open;requests=[]
 class Short:
  def __init__(self,s):self.s=s
  def __enter__(self):return self
  def __exit__(self,*a):self.s.close()
  def __getattr__(self,k):return getattr(self.s,k)
  def read(self,n=-1):
   assert 0<n<=32<<20;requests.append(n);return self.s.read(min(2,n))
 def opened(path,*a,**k):return Short(original(path,*a,**k))
 with patch.object(Path,'open',new=opened):assert call(p,h)==expected(data,h)
 assert len(requests)>8
@pytest.mark.parametrize('cut',[0,3,9,18])
def test_unexpected_eof_after_preflight_is_oserror(tmp_path,cut):
 p,data,h=setup(tmp_path);original=Path.open
 class Cut:
  def __init__(self,s):self.s=s;self.remaining=cut
  def __enter__(self):return self
  def __exit__(self,*a):self.s.close()
  def __getattr__(self,k):return getattr(self.s,k)
  def read(self,n=-1):
   n=min(n,self.remaining);self.remaining-=n;return self.s.read(n)
 with patch.object(Path,'open',new=lambda path,*a,**k:Cut(original(path,*a,**k))):
  with pytest.raises(OSError):call(p,h)
def test_no_tensor_header_larger_than_file_is_invalid(tmp_path):
 p,data,h=setup(tmp_path,base=999,extents=())
 with pytest.raises(ValueError):call(p,h)
def test_missing_file_error_propagates(tmp_path):
 with patch.object(repair,'header_parts',return_value=(None,None,None,0,None,[],None)):
  with pytest.raises(FileNotFoundError):repair.file_hashes(tmp_path/'missing')
def test_gap_and_header_reads_are_individually_bounded(tmp_path):
 # A sparse gap must be streamed too; no giant in-memory gap read.
 p=tmp_path/'sparse';base=33<<20;p.write_bytes(b'');p.touch();p.open('r+b').close()
 with p.open('r+b') as f:f.truncate(base+4)
 h=(None,None,None,base,None,[{'relative_offset':0,'shape':[4],'type_id':24,'name':'x'}],None);original=Path.open;reads=[]
 class Bounded:
  def __init__(self,s):self.s=s
  def __enter__(self):return self
  def __exit__(self,*a):self.s.close()
  def __getattr__(self,k):return getattr(self.s,k)
  def read(self,n=-1):assert 0<n<=32<<20;reads.append(n);return self.s.read(n)
 with patch.object(Path,'open',new=lambda path,*a,**k:Bounded(original(path,*a,**k))):a,b=call(p,h)
 assert len(a)==len(b)==64 and b==hashlib.sha256(b'\0'*4).hexdigest() and len(reads)>=3

@pytest.mark.parametrize('value',[None,float('inf'),float('-inf'),object()])
def test_invalid_offset_types_are_valueerrors_before_any_conversion(tmp_path,value):
 p,data,h=setup(tmp_path);h[5][0]['relative_offset']=value
 with pytest.raises(ValueError):call(p,h)
