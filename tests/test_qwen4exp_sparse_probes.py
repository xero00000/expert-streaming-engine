import numpy as np
import pytest
from tools.qwen4exp_projection_order import locate_heads,head_block,cyclic_source_order

@pytest.mark.parametrize('heads',[[3,1],[5,2,0],[4],[2,5,1]])
@pytest.mark.parametrize('expectation',['cyclic','identity'])
def test_packed_sparse_row_probes_keep_logical_head_ids(heads,expectation):
 rng=np.random.default_rng(312);blocks=rng.normal(size=(6,2,4)).astype(np.float32)
 order=cyclic_source_order(2,6) if expectation=='cyclic' else np.arange(6)
 stored=np.concatenate([blocks[h] for h in order]);packed=np.concatenate([blocks[h] for h in heads])
 a,b=packed.copy(),stored.copy();result=locate_heads(packed,stored,heads,2,6,2,'rows',expectation)
 assert result['all_forward_located'] and result['all_reverse_located']
 assert [r['source_head'] for r in result['forward']]==heads
 assert [r['located_source_head'] for r in result['reverse']]==heads
 assert result['quantization']['matched_max_error']==0
 np.testing.assert_array_equal(packed,a);np.testing.assert_array_equal(stored,b)

def test_sparse_column_ids_remain_global_and_row_offsets_work():
 rng=np.random.default_rng(42);blocks=rng.normal(size=(6,3,2)).astype(np.float32);order=cyclic_source_order(2,6)
 source=np.concatenate(list(blocks),axis=1);stored=np.concatenate([blocks[h] for h in order],axis=1)
 result=locate_heads(source,stored,[5,2],2,6,2,'columns','cyclic')
 assert result['all_forward_located'] and result['all_reverse_located']
 row_blocks=rng.normal(size=(6,2,3)).astype(np.float32)
 stored=np.concatenate([np.zeros((4,3),np.float32),np.concatenate([row_blocks[h] for h in order])])
 result=locate_heads(np.concatenate([row_blocks[5],row_blocks[2]]),stored,[5,2],2,6,2,'rows','cyclic',2)
 assert result['all_forward_located'] and result['all_reverse_located']

@pytest.mark.parametrize('head,width,axis',[(3,2,'rows'),(2,3,'rows'),(2,3,'columns'),(3,2,'columns'),(True,2,'rows'),(0,False,'columns'),(1.5,2,'rows')])
def test_head_block_rejects_truncated_or_noninteger_requests(head,width,axis):
 with pytest.raises(ValueError):head_block(np.ones((5,5)),head,width,axis)

@pytest.mark.parametrize('matrix',[np.ones(5),np.ones((1,2,3))])
def test_head_block_requires_two_dimensions(matrix):
 with pytest.raises(ValueError):head_block(matrix,0,1,'rows')

def test_head_block_returns_exact_flattened_noncontiguous_slice():
 m=np.arange(48).reshape(6,8)[:,::2]
 np.testing.assert_array_equal(head_block(m,1,2,'rows'),m[2:4,:].reshape(-1))
 np.testing.assert_array_equal(head_block(m,1,2,'columns'),m[:,2:4].reshape(-1))


import numpy as np
import pytest
from tools.qwen4exp_projection_order import head_block
def test_existing_numpy_integer_index_domain_is_preserved():
 m=np.arange(24).reshape(6,4)
 np.testing.assert_array_equal(head_block(m,np.int64(1),np.int64(2),'rows'),m[2:4].reshape(-1))
def test_numpy_unsigned_index_arithmetic_cannot_wrap_to_a_valid_block():
 with pytest.raises(ValueError):head_block(np.ones((2,2)),np.uint64(2**64-1),np.uint64(1),'rows')
