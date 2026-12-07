import numpy as np
import pytest
from tools.qwen4exp_head_order import compare_head_order

@pytest.mark.parametrize('source,stored,expected',[(np.array([0,255],np.uint8),np.array([1,254],np.uint8),1.),(np.array([-128,127],np.int8),np.array([127,-128],np.int8),255.),(np.array([3e38,0],np.float32),np.array([-3e38,0],np.float32),float(np.float64(np.float32(3e38))*2))])
def test_error_metrics_do_not_overflow_in_input_dtype(source,stored,expected):
 before=source.copy();other=stored.copy()
 with np.errstate(over='raise',invalid='raise'):r=compare_head_order(source,stored,1,2,1,'norm')
 assert r['identity_max_error']==expected and r['cyclic_max_error']==expected
 assert np.isfinite(r['identity_max_error']) and not r['cyclic_exact']
 np.testing.assert_array_equal(source,before);np.testing.assert_array_equal(stored,other)

@pytest.mark.parametrize('key,heads,width',[(True,2,1),(1,True,1),(1,2,True),(1.,2,1),(1,2.,1),(1,2,1.),(0,2,1),(1,2,0)])
def test_grouped_geometry_requires_positive_exact_integers(key,heads,width):
 with pytest.raises(ValueError):compare_head_order(np.ones(2),np.ones(2),key,heads,width,'norm')

@pytest.mark.parametrize('array',[np.array(1.),np.array([]),np.array(['a','b']),np.array([1,2],object),np.array([1j,2j]),np.array([True,False])])
def test_invalid_array_domains_raise_valueerror(array):
 with pytest.raises(ValueError):compare_head_order(array,array,1,2,1,'norm')

def test_unrepresentable_float64_error_is_rejected():
 with pytest.raises(ValueError):compare_head_order(np.array([1e308]),np.array([-1e308]),1,1,1,'norm')

def test_valid_cyclic_convolution_and_head_report_still_distinguish_order():
 source=np.arange(30,dtype=np.float32).reshape(10,3);order=np.array([0,3,1,4,2,5]);expected=np.concatenate([source[:4],source[4:][order]])
 r=compare_head_order(source,expected,2,6,1,'conv')
 assert r['cyclic_exact'] and r['cyclic_max_error']==0 and r['identity_max_error']>0


import numpy as np
import pytest
from tools.qwen4exp_head_order import compare_head_order
@pytest.mark.parametrize('dtype,left,right,expected',[(np.uint64,2**64-1,2**64-2,1.),(np.int64,2**63-1,2**63-2,1.),(np.int64,-2**63,-2**63+1,1.),(np.uint64,2**64-1,0,float(2**64-1)),(np.int64,-2**63,2**63-1,float(2**64-1))])
def test_large_integer_errors_preserve_units_and_full_range(dtype,left,right,expected):
 source=np.full(4,left,dtype=dtype);stored=np.full(4,right,dtype=dtype)
 r=compare_head_order(source,stored,2,4,1,'head')
 assert r['identity_max_error']==expected and r['cyclic_max_error']==expected and not r['cyclic_exact']
