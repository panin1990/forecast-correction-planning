from navigate import run,c
import sadl_model as s
mu,std=s.action_stats()
run(s.load(device=c.device),'sadl',std.numpy(),mu.numpy())
