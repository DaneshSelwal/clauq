# Bibliography

Cite the papers of the methods you use, and clauq itself through
[`CITATION.cff`](https://github.com/DaneshSelwal/clauq/blob/main/CITATION.cff).

## Conformal prediction

* Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
* Vovk, V., Lindsay, D., Nouretdinov, I. and Gammerman, A. (2003). Mondrian confidence machine.
  Technical report, Royal Holloway, University of London. *(class-conditional calibration)*
* Papadopoulos, H., Proedrou, K., Vovk, V. and Gammerman, A. (2002). Inductive confidence machines for
  regression. *ECML 2002*. *(split conformal)*
* Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. (2018). Distribution-free predictive
  inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111.
* Angelopoulos, A. N. and Bates, S. (2023). Conformal prediction: a gentle introduction. *Foundations and
  Trends in Machine Learning*, 16(4), 494–591.

## Scores and class-wise methods

* Sadinle, M., Lei, J. and Wasserman, L. (2019). Least ambiguous set-valued classifiers with bounded error
  levels. *Journal of the American Statistical Association*, 114(525), 223–234. *(LAC)*
* Romano, Y., Sesia, M. and Candès, E. J. (2020). Classification with valid and adaptive coverage.
  *Advances in Neural Information Processing Systems 33*. *(APS)*
* Angelopoulos, A. N., Bates, S., Malik, J. and Jordan, M. I. (2021). Uncertainty sets for image classifiers
  using conformal prediction. *ICLR 2021*. *(RAPS)*
* Huang, J., Xi, H., Zhang, L., Yao, H., Qiu, Y. and Wei, H. (2024). Conformal prediction for deep classifier
  via label ranking. *ICML 2024*, PMLR 235, 20331–20347. [arXiv:2310.06430](https://arxiv.org/abs/2310.06430). *(SAPS)*
* Ding, T., Angelopoulos, A. N., Bates, S., Jordan, M. I. and Tibshirani, R. J. (2023). Class-conditional
  conformal prediction with many classes. *Advances in Neural Information Processing Systems 36*. *(clustered)*
* Shi, Y., Ghosh, S., Belkhouja, T., Doppa, J. R. and Yan, Y. (2024). Conformal prediction for class-wise
  coverage via augmented label rank calibration. *Advances in Neural Information Processing Systems 37*.
  [arXiv:2406.06818](https://arxiv.org/abs/2406.06818). *(RC3P)*
* Liu, K., Sun, T., Zeng, H., Zhang, Y., Pun, C.-M. and Vong, C.-M. (2024). Spatial-aware conformal prediction
  for trustworthy hyperspectral image classification. [arXiv:2409.01236](https://arxiv.org/abs/2409.01236);
  IEEE, 2025. *(SACP)*

## Ensembles and imprecise probabilities

* Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017). Simple and scalable predictive uncertainty
  estimation using deep ensembles. *Advances in Neural Information Processing Systems 30*.
* Depeweg, S., Hernández-Lobato, J. M., Doshi-Velez, F. and Udluft, S. (2018). Decomposition of uncertainty
  in Bayesian deep learning for efficient and risk-sensitive learning. *ICML 2018*, PMLR 80.
* Troffaes, M. C. M. (2007). Decision making under uncertainty using imprecise probabilities.
  *International Journal of Approximate Reasoning*, 45(1), 17–29.

## Calibration metrics

* Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather
  Review*, 78(1), 1–3.
* Naeini, M. P., Cooper, G. and Hauskrecht, M. (2015). Obtaining well calibrated probabilities using
  Bayesian binning. *AAAI 2015*.
* Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks.
  *ICML 2017*, PMLR 70.
* Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation.
  *Journal of the American Statistical Association*, 102(477), 359–378.

## Network architectures (`clauq.models`)

* Krizhevsky, A., Sutskever, I. and Hinton, G. E. (2012). ImageNet classification with deep convolutional
  neural networks. *Advances in Neural Information Processing Systems 25*.
* Rao, Y., Zhao, W., Zhu, Z., Lu, J. and Zhou, J. (2021). Global filter networks for image classification.
  *Advances in Neural Information Processing Systems 34*.
* Dosovitskiy, A. et al. (2021). An image is worth 16x16 words: transformers for image recognition at scale.
  *ICLR 2021*.
* Ronneberger, O., Fischer, P. and Brox, T. (2015). U-Net: convolutional networks for biomedical image
  segmentation. *MICCAI 2015*.
