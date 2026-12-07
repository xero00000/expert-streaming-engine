import struct
import pytest
from tools.deepseek_v41_gguf_probe import parse_header
def string(x):
 x=x.encode();return struct.pack('<Q',len(x))+x
def fixture(kind=4,value=32,offset=0):
 fmt={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
 payload=string(value) if kind==8 else struct.pack('<'+fmt[kind],value)
 return b'GGUF'+struct.pack('<IQQ',3,1,1)+string('general.alignment')+struct.pack('<I',kind)+payload+string('tensor')+struct.pack('<IQIQ',1,32,0,offset)
@pytest.mark.parametrize('alignment',[1,2,4,8,16,32,64,256])
def test_positive_uint32_power_of_two_is_supported(alignment):
 raw=fixture(value=alignment);meta,tensors,start=parse_header(raw)
 assert meta['general.alignment']==alignment and tensors[0]['relative_offset']==0
 assert start==(len(raw)+alignment-1)//alignment*alignment
@pytest.mark.parametrize('kind,value',[(0,32),(1,32),(2,32),(3,32),(5,32),(6,32.),(7,True),(7,False),(8,'32'),(10,32),(11,32),(12,32.)])
def test_alignment_requires_uint32_metadata_type(kind,value):
 with pytest.raises(ValueError):parse_header(fixture(kind,value))
@pytest.mark.parametrize('value',[0,3,6,31])
def test_invalid_uint32_alignment_is_rejected(value):
 with pytest.raises(ValueError):parse_header(fixture(value=value))
def test_misaligned_tensor_offsets_remain_visible_to_repair_stage():
 _,tensors,_=parse_header(fixture(offset=12));assert tensors[0]['relative_offset']==12
