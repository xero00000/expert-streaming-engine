import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from deepseek_v41_dspark_package import repack_mxfp4
def oracle(packed,scales):
 rows,width=packed.shape;result=np.empty((rows,width//16*17),dtype=np.uint8)
 for r in range(rows):
  codes=[(int(packed[r,i//2])>>(4*(i%2)))&15 for i in range(width*2)]
  for g in range(width//16):
   result[r,g*17]=scales[r,g]
   for j in range(16):result[r,g*17+1+j]=codes[g*32+j]|(codes[g*32+j+16]<<4)
 return result
@pytest.mark.parametrize('rows,width',[(1,16),(2,32),(3,48)])
def test_nibble_order_scale_bytes_and_output_shape_are_exact(rows,width):
 rng=np.random.default_rng(rows+width);p=rng.integers(0,256,(rows,width),dtype=np.uint8);s=rng.integers(0,256,(rows,width//16),dtype=np.uint8)
 before=p.copy();other=s.copy();result=repack_mxfp4(p,s)
 assert result.dtype==np.uint8 and result.shape==(rows,width//16*17)
 np.testing.assert_array_equal(result,oracle(p,s));np.testing.assert_array_equal(p,before);np.testing.assert_array_equal(s,other)
def test_readonly_noncontiguous_inputs_are_preserved():
 p=np.arange(128,dtype=np.uint8).reshape(2,64)[:,::2];s=np.full((2,4),255,dtype=np.uint8)[:,::2]
 p.flags.writeable=False;s.flags.writeable=False
 np.testing.assert_array_equal(repack_mxfp4(p,s),oracle(p,s))
@pytest.mark.parametrize('packed',[np.ones(16,np.uint8),np.ones((1,1,16),np.uint8),np.ones((0,16),np.uint8),np.ones((2,0),np.uint8),np.ones((1,17),np.uint8),np.ones((1,16),np.int16),np.ones((1,16),np.float32),np.ones((1,16),bool),[[1]*16]])
def test_invalid_packed_domains_are_valueerrors(packed):
 with pytest.raises(ValueError):repack_mxfp4(packed,np.ones((1,1),np.uint8))
@pytest.mark.parametrize('scales',[np.ones(2,np.uint8),np.ones((1,2),np.uint8),np.ones((2,1),np.uint8),np.ones((2,2),np.float32),np.ones((2,2),np.int16),np.ones((2,2),bool),[[1,2],[3,4]]])
def test_invalid_scale_domains_are_valueerrors(scales):
 with pytest.raises(ValueError):repack_mxfp4(np.ones((2,32),np.uint8),scales)
def test_shape_validation_survives_optimized_python():
 import subprocess,os
 script="import numpy as n;from deepseek_v41_dspark_package import repack_mxfp4\ntry:repack_mxfp4(n.ones((2,32),n.uint8),n.ones((1,1),n.uint8))\nexcept ValueError:pass\nelse:raise RuntimeError('broadcasting invalid scales accepted under -O')"
 env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'tools')+os.pathsep+os.environ.get('PYTHONPATH',''),PYTHONDONTWRITEBYTECODE='1')
 r=subprocess.run([sys.executable,'-O','-c',script],env=env,capture_output=True,text=True,timeout=10);assert r.returncode==0,r.stdout+r.stderr
