from gymnasium.envs.registration import register


register(
    id='SphereMarlEnv-v0',
    entry_point='sphere_marl_test.sphere_marl:SphereMarlEnv',
)