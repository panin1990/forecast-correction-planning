from table import *
def test_average():
 a=np.array([[1,2,4],[2,3,4]],float);mean,lo,hi=interval(a.mean(1));assert abs(mean-8/3)<1e-8 and abs(lo-7/3)<1e-8 and hi==3
