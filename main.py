import sys
# sys.path.append('/central/home/xjw/workdir/qkid/PAA-KIPM-vna-mb')
from plot.plotBB import *
# from mb.mbEquations import *
# from eff.plot_eff import *
# from res.plotRes import *
# from res.plotScaling import *

from pathlib import Path
script_dir = Path(__file__).resolve().parent
sys.path.append(str(script_dir))

# # ######################################### 9/22/2025 cpad!! sth about amp noise is very wrong... 
output_path = 'output/2025-11-15-bbproposal/'
title = 'bb-theory'
bb_spec_plot(output_path+title)
describe_photon(1e-2)
blackbody_peak(300, debug=True)
print("plot done!")




