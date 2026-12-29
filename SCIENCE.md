# What does CRYOS predict?

A superconducting transition can be detected through loss of DC electrical resistance and through magnetic measurements. For a current I and resistance R, resistive heating is I²R. The Meissner effect adds a separate observation. When cooled into the Meissner state in a sufficiently weak applied field, a bulk superconductor expels magnetic flux from its interior. Fields penetrate a thin surface region. Type-II materials can admit vortices in a mixed state.

In conventional BCS theory, lattice vibrations (phonons) mediate an effective attraction between electrons. Cooper pairs participate in a coherent quantum state. This description motivates studying elemental properties, but it does not supply a universal equation for the diverse materials in the archive. CRYOS learns associations from experiments. It cannot infer a pairing mechanism.

## Why composition alone is ambiguous

A formula provides elemental proportions. For MgB₂ the atomic fractions are 1/3 and 2/3. A weighted mean for elemental property p is therefore (p_Mg + 2p_B)/3. The descriptors omit pressure, processing history, detailed structure and the experimental criterion used to identify a transition. The [audit](AUDIT.md) shows that repeated compositions can have distinct labels. These data alone cannot tell us why.

Under squared error, the optimal predictor given descriptors X is the conditional mean E[Tc | X]. For two identical inputs with labels 10 K and 30 K, predicting 20 K minimizes the sum of squared errors. Its RMSE remains 10 K. A larger neural network cannot distinguish those inputs without additional information.

## What counts as generalization?

The random test can contain variants of training compounds. The grouped test holds out every row with a selected set of elements, regardless of proportions. For example, two different ratios of Mg and B stay together. Adding a third element creates a new group, so closely related compounds may remain on opposite sides. Neither experiment establishes discovery of new superconductors.

## Reading and data

- [Nobel Prize in Physics 1972 · BCS theory](https://www.nobelprize.org/prizes/physics/1972/summary/)
- [Department of Energy · Superconductivity](https://www.energy.gov/science/doe-explainssuperconductivity)
- [Hamidieh · Critical temperature prediction](https://doi.org/10.1016/j.commatsci.2018.07.052)
- [UCI · Data and descriptors](https://archive.ics.uci.edu/dataset/464/superconductivty+data)
