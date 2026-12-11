# Backlog

- [ ] Install the package in the published Docker image. `Dockerfile` installs test tooling only, so `docker run islasgeci/geci_plots:latest geci-plot-cli ...` fails and `README.md` has to work around it with `make install`.
- [ ] Move the Codecov token out of `Makefile`. `codecov_token` is hardcoded in the repository (introduced in `2f2aa8a`); pass it from CI as a secret instead.
- [ ] Extract hardcoded species color dictionary as a input argument `plot_percentage_bar_by_columns()` function. The species color configuration should be a JSON config file input on CLI command `render-species-percentage-coverage-by-quadrant`.
- [ ] Fix the `make mutants` check. `Makefile` runs `expr "{mutmut results | wc -l}" == "0"`, which compares a literal string and exits non-zero (introduced in `285e26a`), so `make mutants` and the CI mutation job fail even when no mutants survive.
- [ ] Stop `plot_points_with_labels()` from mutating its `x_ticks` argument and remove the `x_ticks_modificado` alias. `x_ticks_modificado = x_ticks` aliases the caller's list before overwriting `x_ticks[0]` (introduced in `b352f79`).
