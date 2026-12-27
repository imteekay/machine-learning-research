> SYNTHETIC / MOCK. Shapes use 300 samples; scale depends on assumed depth.

| view                   | shape      | dtype   |     min |       max |   median |   frac_zero |
|:-----------------------|:-----------|:--------|--------:|----------:|---------:|------------:|
| fragment_hist (counts) | 300 x 351  | int64   |   0     | 14323     |  180     |       0.059 |
| end_motif (counts)     | 300 x 256  | int64   |   0     |  2656     |   41     |       0.002 |
| bin_coverage (counts)  | 300 x 500  | int64   | 582     |  7531     | 2012     |       0     |
| meth_counts (cfMeDIP)  | 300 x 2000 | int64   |   0     |   223     |    2     |       0.31  |
| meth_beta (array/WGBS) | 300 x 1000 | float64 |   0     |     1     |    0.411 |       0.03  |
| cfrna (counts)         | 300 x 3000 | int64   |   0     |  2318     |    1     |       0.374 |
| protein (NPX)          | 300 x 1500 | float64 |  -5.247 |    12.975 |    3.991 |       0     |
