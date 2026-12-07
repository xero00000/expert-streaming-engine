import copy,sys,os
from pathlib import Path
from types import MappingProxyType,SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import deepseek_v41_package as package
def fixture(tmp_path):
 arrays=[np.arange(4*w,dtype=np.uint8).reshape(4,w) for w in (64,8,8)];header={};offset=0
 for suffix,a in zip(('weight','scales','biases'),arrays):header['x.'+suffix]={'data_offsets':[offset,offset+a.nbytes]};offset+=a.nbytes
 p=tmp_path/'tensor';p.write_bytes(b'HEADER!!'+b''.join(a.tobytes() for a in arrays));return p,header,np.concatenate(arrays,axis=1)
def call(p,header,base=8,start=1,count=2):
 with p.open('rb') as f:return package.pack_rows(f.fileno(),base,header,'x',start,count)
@pytest.mark.parametrize('start,count',[(0,4),(1,2),(4,0),(np.uint64(1),np.int64(2))])
def test_valid_planes_keep_exact_interleaving_and_inputs(tmp_path,start,count):
 p,h,expected=fixture(tmp_path);before=copy.deepcopy(h);actual=call(p,h,start=start,count=count)
 assert actual.dtype==np.uint8 and actual.shape==(count,80);np.testing.assert_array_equal(actual,expected[int(start):int(start)+int(count)]);assert h==before
 def freeze(d):return MappingProxyType({k:MappingProxyType(v) for k,v in d.items()})
 np.testing.assert_array_equal(call(p,freeze(h),start=start,count=count),actual)
@pytest.mark.parametrize('field,value',[('base',-1),('base',True),('base',1.),('base',np.uint64(2**64-1)),('start',-1),('start',True),('start',1.),('start',np.uint64(2**64-1)),('count',-1),('count',False),('count',1.),('count',2**64),('count',(1<<20)+1),('start',4)])
def test_invalid_request_geometry_precedes_allocation_and_io(tmp_path,monkeypatch,field,value):
 p,h,_=fixture(tmp_path);kw={'base':8,'start':1,'count':2};kw[field]=value
 monkeypatch.setattr(package.np,'empty',lambda *a,**k:pytest.fail('invalid request reached allocation'));monkeypatch.setattr(package.os,'pread',lambda *a:pytest.fail('invalid request reached pread'))
 with pytest.raises(ValueError):call(p,h,**kw)
@pytest.mark.parametrize('header',[None,[],SimpleNamespace(keys=None),{}, {'x.weight':None}])
def test_invalid_mappings_are_valueerrors_before_allocation(tmp_path,monkeypatch,header):
 p,h,_=fixture(tmp_path);monkeypatch.setattr(package.np,'empty',lambda *a,**k:pytest.fail('invalid mapping reached allocation'))
 with pytest.raises(ValueError):call(p,header)
@pytest.mark.parametrize('offsets',[None,[],[0],[0,1,2],[-1,255],[0.,256],[False,256],[256,0],[0,255],[0,np.uint64(2**64-1)]])
def test_invalid_plane_extents_precede_allocation(tmp_path,monkeypatch,offsets):
 p,h,_=fixture(tmp_path);h['x.weight']['data_offsets']=offsets;monkeypatch.setattr(package.np,'empty',lambda *a,**k:pytest.fail('invalid extent reached allocation'))
 with pytest.raises(ValueError):call(p,h)
@pytest.mark.parametrize('case',['rows','overlap','file_size'])
def test_inconsistent_rows_overlaps_and_out_of_file_planes_are_rejected(tmp_path,monkeypatch,case):
 p,h,_=fixture(tmp_path)
 if case=='rows':h['x.biases']['data_offsets'][1]-=8
 elif case=='overlap':h['x.scales']['data_offsets']=[0,32]
 else:h['x.biases']['data_offsets']=[320,352]
 monkeypatch.setattr(package.np,'empty',lambda *a,**k:pytest.fail('bad planes reached allocation'))
 with pytest.raises(ValueError):call(p,h)
def test_partial_preads_are_completed_with_bounded_progress(tmp_path,monkeypatch):
 p,h,expected=fixture(tmp_path);original=os.pread;calls=[]
 def short(fd,size,offset):calls.append((size,offset));return original(fd,min(size,3),offset)
 monkeypatch.setattr(package.os,'pread',short);np.testing.assert_array_equal(call(p,h),expected[1:3]);assert len(calls)>3 and max(n for n,o in calls)<=128
def test_eof_before_requested_plane_finishes_is_oserror(tmp_path,monkeypatch):
 p,h,_=fixture(tmp_path);monkeypatch.setattr(package.os,'pread',lambda *a:b'')
 with pytest.raises(OSError):call(p,h)
def test_zero_count_does_not_read_payload(tmp_path,monkeypatch):
 p,h,_=fixture(tmp_path);monkeypatch.setattr(package.os,'pread',lambda *a:pytest.fail('empty selection reached pread'));assert call(p,h,start=4,count=0).shape==(0,80)

@pytest.mark.parametrize('start,count',[(0,1),(4,0)])
def test_full_plane_includes_header_base_even_when_selected_rows_fit(tmp_path,monkeypatch,start,count):
 p,h,_=fixture(tmp_path);h['x.biases']['data_offsets']=[296,328]
 monkeypatch.setattr(package.np,'empty',lambda *a,**k:pytest.fail('out-of-file declared plane reached allocation'))
 with pytest.raises(ValueError):call(p,h,start=start,count=count)
