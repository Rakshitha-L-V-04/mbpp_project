# MBPP results summary

Generated 2026-11-30 12:06 from 18 log files, 360 task-runs.

Models: Llama-3.2-1B-Instruct, Qwen2.5-Coder-1.5B-Instruct

## Simple summary

```
qwen   run 1    setup A :  45.0 %  9/20  |  GPU  1.31 s/task (  26.2 s total)  |  time  1.31 s/task (  26.2 s total)  |   216.1 tokens/task
qwen   run 1    setup B :  60.0 %  12/20  |  GPU  9.07 s/task ( 181.4 s total)  |  time  9.07 s/task ( 181.5 s total)  |  1059.2 tokens/task
qwen   run 1    setup C :  50.0 %  10/20  |  GPU 10.32 s/task ( 206.4 s total)  |  time 10.32 s/task ( 206.5 s total)  |  1142.3 tokens/task

qwen   run 2    setup A :  45.0 %  9/20  |  GPU  1.31 s/task (  26.2 s total)  |  time  1.31 s/task (  26.2 s total)  |   216.1 tokens/task
qwen   run 2    setup B :  60.0 %  12/20  |  GPU  9.22 s/task ( 184.3 s total)  |  time  9.22 s/task ( 184.4 s total)  |  1059.2 tokens/task
qwen   run 2    setup C :  50.0 %  10/20  |  GPU 10.36 s/task ( 207.1 s total)  |  time 10.36 s/task ( 207.2 s total)  |  1142.3 tokens/task

qwen   run 3    setup A :  45.0 %  9/20  |  GPU  1.30 s/task (  26.0 s total)  |  time  1.30 s/task (  26.1 s total)  |   216.1 tokens/task
qwen   run 3    setup B :  60.0 %  12/20  |  GPU  9.22 s/task ( 184.5 s total)  |  time  9.23 s/task ( 184.6 s total)  |  1059.2 tokens/task
qwen   run 3    setup C :  50.0 %  10/20  |  GPU 10.20 s/task ( 204.1 s total)  |  time 10.21 s/task ( 204.2 s total)  |  1142.3 tokens/task

qwen   ALL runs setup A :  45.0 %  27/60 (identical in 3 runs)  |  GPU  1.31 s/task (  78.4 s total)  |  time  1.31 s/task (  78.5 s total)  |   216.1 tokens/task
qwen   ALL runs setup B :  60.0 %  36/60 (identical in 3 runs)  |  GPU  9.17 s/task ( 550.2 s total)  |  time  9.18 s/task ( 550.5 s total)  |  1059.2 tokens/task
qwen   ALL runs setup C :  50.0 %  30/60 (identical in 3 runs)  |  GPU 10.29 s/task ( 617.6 s total)  |  time 10.30 s/task ( 617.9 s total)  |  1142.3 tokens/task

------------------------------------------------------------

llama  run 1    setup A :  50.0 %  10/20  |  GPU  0.83 s/task (  16.6 s total)  |  time  0.83 s/task (  16.6 s total)  |   236.8 tokens/task
llama  run 1    setup B :  35.0 %  7/20  |  GPU  7.12 s/task ( 142.4 s total)  |  time  7.12 s/task ( 142.5 s total)  |  1303.3 tokens/task
llama  run 1    setup C :  25.0 %  5/20  |  GPU  6.23 s/task ( 124.6 s total)  |  time  6.24 s/task ( 124.7 s total)  |  1084.0 tokens/task

llama  run 2    setup A :  50.0 %  10/20  |  GPU  0.86 s/task (  17.1 s total)  |  time  0.86 s/task (  17.2 s total)  |   236.8 tokens/task
llama  run 2    setup B :  35.0 %  7/20  |  GPU  7.12 s/task ( 142.3 s total)  |  time  7.12 s/task ( 142.4 s total)  |  1303.3 tokens/task
llama  run 2    setup C :  25.0 %  5/20  |  GPU  6.14 s/task ( 122.8 s total)  |  time  6.15 s/task ( 122.9 s total)  |  1084.0 tokens/task

llama  run 3    setup A :  50.0 %  10/20  |  GPU  0.85 s/task (  16.9 s total)  |  time  0.85 s/task (  17.0 s total)  |   236.8 tokens/task
llama  run 3    setup B :  35.0 %  7/20  |  GPU  7.22 s/task ( 144.4 s total)  |  time  7.22 s/task ( 144.5 s total)  |  1303.3 tokens/task
llama  run 3    setup C :  25.0 %  5/20  |  GPU  6.19 s/task ( 123.8 s total)  |  time  6.20 s/task ( 123.9 s total)  |  1084.0 tokens/task

llama  ALL runs setup A :  50.0 %  30/60 (identical in 3 runs)  |  GPU  0.84 s/task (  50.6 s total)  |  time  0.85 s/task (  50.8 s total)  |   236.8 tokens/task
llama  ALL runs setup B :  35.0 %  21/60 (identical in 3 runs)  |  GPU  7.15 s/task ( 429.1 s total)  |  time  7.16 s/task ( 429.4 s total)  |  1303.3 tokens/task
llama  ALL runs setup C :  25.0 %  15/60 (identical in 3 runs)  |  GPU  6.19 s/task ( 371.3 s total)  |  time  6.19 s/task ( 371.5 s total)  |  1084.0 tokens/task
```

## Per run

```
                                       tasks  passed  pass_rate  avg_tokens  avg_gpu_s  avg_wall_s  code_cut_off  plan_cut_off
model                       setup run                                                                                         
Llama-3.2-1B-Instruct       A     1       20      10       0.50      236.85       0.83        0.83             0             0
                                  2       20      10       0.50      236.85       0.86        0.86             0             0
                                  3       20      10       0.50      236.85       0.85        0.85             0             0
                            B     1       20       7       0.35     1303.35       7.12        7.12             0             0
                                  2       20       7       0.35     1303.35       7.12        7.12             0             0
                                  3       20       7       0.35     1303.35       7.22        7.22             0             0
                            C     1       20       5       0.25     1084.00       6.23        6.24             0             0
                                  2       20       5       0.25     1084.00       6.14        6.15             0             0
                                  3       20       5       0.25     1084.00       6.19        6.20             0             0
Qwen2.5-Coder-1.5B-Instruct A     1       20       9       0.45      216.10       1.31        1.31             0             0
                                  2       20       9       0.45      216.10       1.31        1.31             0             0
                                  3       20       9       0.45      216.10       1.30        1.30             0             0
                            B     1       20      12       0.60     1059.20       9.07        9.07             0             0
                                  2       20      12       0.60     1059.20       9.22        9.22             0             0
                                  3       20      12       0.60     1059.20       9.22        9.23             0             0
                            C     1       20      10       0.50     1142.35      10.32       10.32             0             0
                                  2       20      10       0.50     1142.35      10.36       10.36             0             0
                                  3       20      10       0.50     1142.35      10.20       10.21             0             0
```

## Per setup (all runs together)

```
                                   runs  attempts  passed  pass_at_1  avg_tokens  avg_gpu_s  avg_wall_s
model                       setup                                                                      
Llama-3.2-1B-Instruct       A         3        60      30       0.50      236.85      0.844       0.847
                            B         3        60      21       0.35     1303.35      7.151       7.156
                            C         3        60      15       0.25     1084.00      6.188       6.192
Qwen2.5-Coder-1.5B-Instruct A         3        60      27       0.45      216.10      1.306       1.309
                            B         3        60      36       0.60     1059.20      9.170       9.175
                            C         3        60      30       0.50     1142.35     10.293      10.298
```

## Failure reasons (count of failed task-runs)

```
fail_reason                        mixed  runtime_error  timeout  wrong_answer
model                       setup                                             
Llama-3.2-1B-Instruct       A          0             12        0            18
                            B          0              6        3            30
                            C          0             12        0            33
Qwen2.5-Coder-1.5B-Instruct A          3              3        0            27
                            B          0              3        0            21
                            C          3              3        0            24
```

## Tasks where setups disagree (number of passing runs)

```
setup                                A  B  C
model                       task_id         
Llama-3.2-1B-Instruct       16       3  0  0
                            77       0  0  3
                            104      3  3  0
                            119      3  0  0
                            135      3  0  0
                            168      3  3  0
                            309      3  0  0
                            399      0  3  0
Qwen2.5-Coder-1.5B-Instruct 16       3  0  0
                            77       0  3  3
                            91       0  3  3
                            99       0  3  3
                            104      0  3  0
                            165      3  3  0
                            399      3  0  0
                            445      0  3  3
```

## Suspicious code extractions

```
None
```

