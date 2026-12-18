from explain import *
def test_decomp():
 e=torch.tensor([[[1.,2.],[3.,4.]]]);total,common,res=decompose(e);assert (total.item(),common.item(),res.item())==(15,13,2)
def test_cross():
 x=np.array([[[[45,0],[112,0],[123,0]]],[[[126,0],[124,0],[80,0]]]])
 assert crossing(x,np.array([45,126])).tolist()==[[False],[True]]
