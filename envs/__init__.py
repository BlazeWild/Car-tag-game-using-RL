from gymnasium.envs.registration import register

register(
    id='ChaseEnv-v0',
    entry_point='envs.chase_env:ChaseEnv',
)

register(
    id='ChaseMarlEnv-v0',
    entry_point='envs.marl_env:ChaseMarlEnv',
)