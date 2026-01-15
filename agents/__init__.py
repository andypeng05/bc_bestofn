from agents.bc import BCAgent
from agents.bc_gaussian import BCGaussianAgent
from agents.fql import FQLAgent
from agents.iql import IQLAgent

agents = dict(
    fql=FQLAgent,
    iql=IQLAgent,
    bc=BCAgent,
    bc_gaussian=BCGaussianAgent,
)
