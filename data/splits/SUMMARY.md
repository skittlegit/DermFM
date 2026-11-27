# Split summary

```
label_cancer    cancer  no label  not_cancer    All
split                                              
ak_side              0       703           0    703
ddi_hold            35         0          98    133
ddi_train          101         0         290    391
ddi_val             35         0          97    132
dermacon_other       0         0        5379   5379
dermacon_test       19         0          46     65
excluded             5       922          19    946
midas_test         161         0         116    277
midas_train        479         0         346    825
midas_val          162         0         116    278
test               636         0        2955   3591
train             1904         0        8865  10769
val                636         0        2956   3592
All               4173      1625       21283  27081
```

## By type of lesion

```
label_fine        ak   bcc  benign  mel  non_tumour  other_benign_tumour  rare_cancer   scc  unlabelled    All
split                                                                                                         
ak_side          703     0       0    0           0                    0            0     0           0    703
ddi_hold           2     7      48    2           0                    0            9    15          50    133
ddi_train          2    32     155   17           0                    0           18    29         138    391
ddi_val            0    10      52    2           0                    0           13     9          46    132
dermacon_other     0     0       0    0           0                    0            0     0        5379   5379
dermacon_test      0    10      46    2           0                    0            0     7           0     65
excluded         329     0       2    0          13                    2            4     1         595    946
midas_test         0    80     116   32           0                    0            0    49           0    277
midas_train        0   241     346   92           0                    0            0   146           0    825
midas_val          0    81     116   31           0                    0            0    50           0    278
test               0   288     210  126        2413                  332           68   154           0   3591
train              0   865     629  374        7240                  996          202   463           0  10769
val                0   288     210  125        2414                  332           68   155           0   3592
All             1036  1902    1930  803       12080                 1662          382  1078        6208  27081
```

## train / val / test by dataset

```
label_cancer          cancer  not_cancer    All
split dataset                                  
test  fitzpatrick17k     418        2859   3277
      pad_ufes_20        218          96    314
train fitzpatrick17k    1251        8578   9829
      pad_ufes_20        653         287    940
val   fitzpatrick17k     418        2860   3278
      pad_ufes_20        218          96    314
All                     3176       14776  17952
```
