<a href="http://mc-stan.org">
<img src="https://raw.githubusercontent.com/stan-dev/logos/master/logo.png" width=200 alt="Stan Logo"/>
</a>

<b>Stan</b> is a C++ package providing

* full Bayesian inference using the No-U-Turn sampler (NUTS), a variant of Hamiltonian Monte Carlo (HMC),
* approximate Bayesian inference using automatic differentiation variational inference (ADVI), and
* penalized maximum likelihood estimation (MLE) using L-BFGS optimization.

It is built on top of the [Stan Math library](https://github.com/stan-dev/math), which provides

* a full first- and higher-order automatic differentiation library based on C++ template overloads, and
* a supporting fully-templated matrix, linear algebra, and probability special function library.

There are interfaces available in R, Python, MATLAB, Julia, Stata, Mathematica, and for the command line.

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.597268-blue)](https://doi.org/10.5281/zenodo.597268)

Home Page
---------
Stan's home page, with links to everything you'll need to use Stan is:

[http://mc-stan.org/](http://mc-stan.org/)

Interfaces
----------
There are separate repositories in the stan-dev GitHub organization for the interfaces, higher-level libraries and lower-level libraries.  

Source Repository
-----------------
Stan's source-code repository is hosted here on GitHub.

Runtime output metadata (fork extension)
---------------------------------------
This fork's 2.40.1 adds two optional virtual methods on
`stan::model::model_base`:

```cpp
std::string get_constrained_sizedtypes() const;
std::string get_unconstrained_sizedtypes() const;
```

Call them on the same constructed model instance used for the request.
The returned JSON array contains parameters, transformed parameters, and
generated quantities in declaration order. Each entry has `name`, `block`,
and a recursive `type`. For example, a bound `matrix[3, 0] grid` retains
both axes even though it has no scalar values:

```json
[{"name":"grid","type":{"name":"matrix","rows":3,"cols":0},"block":"parameters"}]
```

The JSON is the existing stanc output, without normalization: scalar types
have a `name`; vectors have `length`; matrices have `rows` and `cols`;
arrays have `length` and `element_type`; tuples have ordered `element_types`
and a string-valued `num_elements`. Dimensions are JSON integers. The
unconstrained method reports parameter representations before constraint
transforms, such as a length `K - 1` vector for a length `K` simplex.
Transformed parameters and generated quantities retain their value types.

Construction still performs data validation and transformed-data work.
These queries do not execute the density, transformed parameters, or
generated quantities, and need no draws or parameter vector. Do not cache
the result by program identity: dimensions belong to the instance's data
and transformed data, including any constructor-seed-dependent values.

Existing stanc-generated methods with these signatures override the virtual
methods automatically, including through `model_base_crtp`. Custom or older
models that omit a method remain source-compatible; querying that method
throws `std::logic_error` naming the unsupported capability. A supported
model with no outputs returns `[]`. Other model errors propagate normally.
Recompile models and consumers together: adding virtual methods changes the
C++ interface and does not upgrade previously built binaries. Consumers
should pin this fork's published commit; upstream 2.40.0 lacks these methods
on `model_base` (see [Stan issue #3175](https://github.com/stan-dev/stan/issues/3175)).

Licensing
---------
The Stan math library, core Stan code, and CmdStan are licensed under new BSD. RStan and PyStan are licensed under GPLv3, with other interfaces having other open-source licenses.

Note that the Stan math library depends on the Intel TBB library which is licensed under the Apache 2.0 license. This dependency implies an additional restriction as compared to the new BSD lincense alone. The Apache 2.0 license is incompatible with GPL-2 licensed code if distributed as a unitary binary. You may refer to the Licensing page on the [Stan wiki](https://github.com/stan-dev/stan/wiki/Stan-Licensing).
