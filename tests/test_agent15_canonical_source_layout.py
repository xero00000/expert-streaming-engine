import copy,sys,struct
from pathlib import Path
from unittest.mock import patch
from types import MappingProxyType
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import deepseek_v41_package as package

def setup(tmp_path,offsets=(8,0),alignment=32):
 records={'general.name':package.record('general.name',8,'tiny'),'deepseek4.old':package.record('deepseek4.old',4,1)}
 if isinstance(alignment,int) and not isinstance(alignment,bool) and 0<alignment<2**32 and alignment!=32:records['general.alignment']=package.record('general.alignment',4,alignment)
 tensors=[{'name':str(i),'shape':[2],'type_id':0,'relative_offset':o} for i,o in enumerate(offsets)];p=tmp_path/'source';p.write_bytes(b'H'*32+b'0123456789abcdefghijklmn')
 return p,(records,b'',len(tensors),32,{'general.alignment':alignment},tensors,b'H'*32)
def call(p,h,extra=None):
 with patch.object(package,'header_parts',return_value=h):return package.canonical_header(p,{} if extra is None else extra)
@pytest.mark.parametrize('offsets,alignment',[((8,0),32),((1,12),64),((),32),((0,),1),((np.uint64(0),np.uint64(8)),32)])
def test_canonical_layout_preserves_records_tensor_order_and_original_inputs(tmp_path,offsets,alignment):
 p,h=setup(tmp_path,offsets,alignment);before=copy.deepcopy(h);extra=MappingProxyType({'custom':package.record('custom',8,'héllo')});header,base,raw,tensors=call(p,h,extra)
 meta,rewritten,newbase=package.parse_header(header);expected_meta={'general.name':'tiny','custom':'héllo'}
 if alignment!=32:expected_meta['general.alignment']=alignment
 assert meta==expected_meta and base==32 and raw==h[6] and tensors==h[5] and h==before and newbase==len(header)
 assert [t['name'] for t in rewritten]==[t['name'] for t in tensors]
 expected={};cursor=0
 for t in sorted(tensors,key=lambda t:t['relative_offset']):cursor+=-cursor%alignment;expected[t['name']]=cursor;cursor+=8
 assert {t['name']:t['relative_offset'] for t in rewritten}==expected
 assert len(header)%alignment==0
@pytest.mark.parametrize('value',[-1,True,False,1.5,'0',np.uint64(2**64-1)])
def test_bad_source_offsets_rejected_before_encoding(tmp_path,monkeypatch,value):
 p,h=setup(tmp_path);h[5][0]['relative_offset']=value;monkeypatch.setattr(package,'string',lambda *a:pytest.fail('invalid extent reached encoding'))
 with pytest.raises(ValueError):call(p,h)
@pytest.mark.parametrize('case',['overlap','duplicate','outside','header_base','raw_header'])
def test_invalid_complete_geometry_is_rejected(tmp_path,monkeypatch,case):
 p,h=setup(tmp_path);h=list(h)
 if case=='overlap':h[5][0]['relative_offset']=4
 elif case=='duplicate':h[5][1]['name']=h[5][0]['name']
 elif case=='outside':h[5][0]['relative_offset']=20
 elif case=='header_base':h[3]=True
 else:h[6]=b'H'
 monkeypatch.setattr(package,'string',lambda *a:pytest.fail('invalid geometry reached encoding'))
 with pytest.raises(ValueError):call(p,h)
@pytest.mark.parametrize('alignment',[0,-1,True,1.5,'32',3,(1<<20)+1,1<<21])
def test_alignment_budget_is_validated_before_encoding(tmp_path,monkeypatch,alignment):
 p,h=setup(tmp_path,alignment=alignment);monkeypatch.setattr(package,'string',lambda *a:pytest.fail('invalid alignment reached encoding'))
 with pytest.raises(ValueError):call(p,h)
@pytest.mark.parametrize('extra',[None,[],{'a':'text'},{1:b'data'}])
def test_extra_metadata_is_a_string_to_bytes_mapping(tmp_path,extra):
 p,h=setup(tmp_path)
 with patch.object(package,'header_parts',return_value=h):
  with pytest.raises(ValueError):package.canonical_header(p,extra)
def test_real_alignment_record_and_replacement_order(tmp_path):
 p,h=setup(tmp_path,alignment=64);h[0]['general.alignment']=package.record('general.alignment',4,64);extra={'general.name':package.record('general.name',8,'updated')}
 header,*_=call(p,h,extra);meta,tensors,base=package.parse_header(header)
 assert meta['general.name']=='updated' and meta['general.alignment']==64 and [t['relative_offset'] for t in tensors]==[64,0] and base==len(header) and base%64==0
 assert p.read_bytes().startswith(b'H'*32)
def test_missing_source_file_is_filesystem_error(tmp_path):
 p,h=setup(tmp_path);p.unlink()
 with pytest.raises(FileNotFoundError):call(p,h)

@pytest.mark.parametrize('value',[None,float('inf'),float('-inf'),object()])
def test_invalid_offsets_are_checked_before_sort_coercion(tmp_path,value):
 p,h=setup(tmp_path);h[5][0]['relative_offset']=value
 with pytest.raises(ValueError):call(p,h)
def test_distinct_tensors_cannot_share_an_identical_source_extent(tmp_path,monkeypatch):
 p,h=setup(tmp_path,offsets=(0,0))
 monkeypatch.setattr(package,'string',lambda *a:pytest.fail('identical overlapping extents reached encoding'))
 with pytest.raises(ValueError):call(p,h)
