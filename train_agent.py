# import boptestGymEnv from ./boptestGymService directory
import sys
sys.path.insert(0, 'boptestGymService')
from boptestGymEnv import BoptestGymEnv

env = BoptestGymEnv(url                   = "http://127.0.0.1:8000",
                    testcase              = 'multizone_office_simple_air',
                    actions               = ['hvac_oveAhu_yOA_u', 'hvac_oveAhu_yRet_u'],
                    observations          = {'hvac_reaZonCor_TZon_y': (280., 310.),
                                             'hvac_reaZonCor_CO2Zon_y': (400., 2000.)},
                    random_start_time     = False,
                    start_time            = 31*24*3600,
                    max_episode_length    = 24*3600,
                    warmup_period         = 24*3600,
                    step_period           = 3600)

obs, _ = env.reset()
print('Core zone temperature: {:.2f} degC'.format(obs[0] - 273.15))
print('Core zone CO2: {:.1f} ppm'.format(obs[1]))
print('Episode starting day: {:.1f} (from beginning of the year)'.format(env.start_time/24/3600))
