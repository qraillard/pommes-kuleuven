.. _nomenclature:

Nomenclature
************

Indices and Index Sets
=======================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`a \in \mathcal{A}`
      - ``area``
      - Areas

    * - :math:`i \in \mathcal{Y}^{inv}`
      - ``year_inv``
      - Investment years

    * - :math:`y \in \mathcal{Y}^{op}`
      - ``year_op``
      - Operation years

    * - :math:`d \in \mathcal{Y}^{dec}`
      - ``year_dec``
      - Decommissioning years (optional in the study coords: derived from the life spans when absent)

    * - :math:`\kappa \in \mathcal{K}`
      - ``operating_condition``
      - Operating conditions, e.g. weather years (optional coordinate: without it the model has no such dimension)

    * - :math:`m \in \mathcal{M}^{tr}`
      - ``transport_mode``
      - Modes of the transport technologies, e.g. a blend and pure methane (optional coordinate: without it, or without a modal technology, the model has no such dimension)

    * - :math:`t \in \mathcal{T}`
      - ``hour``
      - Operation snapshots

    * - :math:`r \in \mathcal{R}_{a}`
      - ``resource``
      - Resources in area :math:`a`

    * - :math:`c \in \mathcal{C}^{tech}_{a, i}`
      - ``conversion_tech``
      - Conversion technologies in area :math:`a` for year :math:`i`

    * - :math:`s \in \mathcal{S}^{tech}_{a, i}`
      - ``storage_tech``
      - Storage technologies in area :math:`a` for year :math:`i`

    * - :math:`w \in \mathcal{W}^{tech}_{a, i}`
      - ``transport_tech``
      - Transport technologies in area :math:`a` for year :math:`i`

    * - :math:`\mathcal{W}^{mod} \subset \mathcal{W}^{tech}`
      - ``transport_tech``
      - Modal transport technologies: those with a defined mode, that is one ``transport_mode_factor`` above 0 (empty without the coordinate ``transport_mode``)

    * - :math:`e \in \mathcal{E}^{tech}_{a, i}`
      - ``net_import_tech``
      - Import/export technologies in area :math:`a` for year :math:`i`

    * - :math:`h \in \mathcal{H}^{type}`
      - ``hour_type``
      - Hour type in TURPE

    * - :math:`j \in \mathcal{J}^{rep}`
      - ``retrofit_year``
      - retrofit years

    * - :math:`L`
      - ``conversion_time_block_hrs``, ``combined_time_block_hrs``, ``transport_time_block_hrs``, ``resource_time_block_hrs``
      - Length in hours of the time blocks of a conversion, combined or transport technology, or forced length of a resource balance (``nan``: step resolution)

    * - :math:`b \in \mathcal{B}_{L}`
      - ``time_block_{L}h``
      - Time blocks of length :math:`L` [h], anchored at the first step of the horizon

    * - :math:`D_{L}(b)`
      - derived
      - Duration of block :math:`b`: the sum of the time step durations in it [h]

    * - :math:`\Delta^0_{L}(b)`
      - derived
      - Duration of the first time step of block :math:`b` [h] (divisor of the block ramps)

    * - :math:`\bar A_{b}`
      - ``conversion_availability`` aggregated by ``conversion_time_block_rule``; ``combined_availability`` and ``transport_availability`` (minimum only)
      - Availability of block :math:`b`: minimum (``min``) or duration-weighted mean (``mean``) of the step availabilities (a combined or a transport technology: minimum)

General Parameters
==================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`d_{a, r, t, y}`
      - ``demand``
      - Exogenous demand of :math:`r` in area :math:`a` in :math:`y` at :math:`t` [MWh]

    * - :math:`\varpi_{y, \kappa}`
      - ``operating_condition_weight``
      - Probability of the operating condition :math:`\kappa` given the operation year :math:`y` [-]. The finite weights of a year sum to 1, ``nan`` means that the condition does not exist in that year (no variable, no constraint), ``0`` keeps the condition at no cost

    * - ``carbon_goal_expected``, ``carbon_goal_area_expected``, ``carbon_goal_group_expected``
      - the same names
      - Boolean flags (default ``False``): the carbon goal holds in each operating condition (``False``) or on the expectation over the conditions of the year (``True``)

    * - ``conversion_max_yearly_production_expected``
      - the same name
      - Boolean flag (default ``False``): the yearly production ceiling holds in each operating condition (``False``) or on the expectation (``True``)

    * - ``net_import_max_yearly_energy_import_expected``, ``net_import_max_yearly_energy_export_expected``
      - the same names
      - Boolean flags (default ``False``): the yearly import (export) ceiling holds in each operating condition (``False``) or on the expectation (``True``)

    * - :math:`\lambda^{curt}_{a, r, y}`
      - ``load_shedding_cost``
      - Energy curtailed cost [€/MWh]

    * - :math:`\lambda^{spill}_{a, r, y}`
      - ``spillage_cost``
      - Resource spillage cost [€/MWh]

    * - :math:`g^{CO_2}_{a, y}`
      - ``carbon_goal``
      - Maximum :math:`\mathrm{CO_2}` emissions in :math:`y` [kg :math:`\mathrm{CO_2}`]

    * - :math:`t^{CO_2}_{a, y}`
      - ``carbon_tax``
      - Carbon tax value in :math:`y` [€/kg :math:`\mathrm{CO_2}`]

    * - :math:`\tau`
      - ``discount_rate``
      - Discount rate [%]

    * - :math:`\alpha_{c}`
      - ``conversion_finance_rate``
      - Conversion tech finance rate [%]

    * - :math:`\alpha_{c1, c2, j}`
      - ``retrofit_finance_rate``
      - retrofit finance rate [%]

    * - :math:`\alpha_{s}`
      - ``storage_finance_rate``
      - Storage tech finance rate [%]

    * - :math:`y_0`
      - ``year_ref``
      - Reference year for actualisation

    * - :math:`\phi_1(\tau,y, y_0)`
      - ``discount_factor``
      - Discount factor [%]

    * - :math:`\phi_2(\alpha, n)`
      - ``crf``
      - Capital recovery factor [%]

    * - :math:`\Delta i = \Delta j = \Delta y`
      - ``planning_step``
      - Time step for investment [year]

    * - :math:`(\Delta T)_{t}`
      - ``hour``
      - Snapshot length [hour]

Retrofit Parameters
=====================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`\beta^{rep}_{c_1,c,j}`
      - ``retrofit_invest_cost``
      - Power capacity cost of retrofitting conversion technology :math:`c_1` to :math:`c` in year :math:`j`  [€/MW]

    * - :math:`q^{rep}_{c_1,c}`
      - ``retrofit_factor``
      - Retrofit factor from conversion technology :math:`c_1` to :math:`c`  [%]

    * :math:`p^{c, min, rep}_{j,c}`
      - ``retrofit_power_capacity_investment_min``
      - Minimum retrofitted capacity into :math:`c` [MW]

    * :math:`p^{c, max, rep}_{j,c}`
      - ``retrofit_power_capacity_investment_max``
      - Maximum retrofitted capacity into :math:`c` [MW]

Conversion Parameters
=====================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`\beta_{c}`
      - ``conversion_invest_cost``
      - Specific overnight cost of :math:`c` [€/MW]

    * - :math:`\omega_{c}`
      - ``conversion_fixed_cost``
      - Fixed OPEX of :math:`c` [€/MW/yr]

    * - :math:`\lambda_{c}`
      - ``conversion_variable_cost``
      - Variable OPEX of :math:`c` [€/MWh]

    * - :math:`a_{y, t, c, i}`
      - ``conversion_availability``
      - Availability of :math:`c` [:math:`0, 1`]

    * - :math:`k_{c, i, r}`
      - ``conversion_factor``
      - Conversion factor for :math:`c` [%]

    * - :math:`\varepsilon^{CO_2}_{c}`
      - ``conversion_emission_factor``
      - :math:`\mathrm{CO_2}` emission rate for :math:`c` [kg :math:`\mathrm{CO_2}/\text{MWh}`]

    * - :math:`l_{c}`
      - ``conversion_life_span``
      - Life length of :math:`c` [year]

    * - :math:`p^{c, min}_{c}`
      - ``conversion_power_capacity_investment_min``
      - Minimum capacity of :math:`c` [MW]

    * - :math:`p^{c, max}_{c}`
      - ``conversion_power_capacity_investment_max``
      - Maximum capacity of :math:`c` [MW]


Storage Parameters
==================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`\beta_{a, i, s}`
      - ``storage_invest_cost_power``
      - Power capacity cost of :math:`s` [€/MW]

    * - :math:`\sigma_{a, i, s}`
      - ``storage_invest_cost_energy``
      - Energy capacity cost of :math:`s` [€/MWh]

    * - :math:`\omega_{a, i, s}`
      - ``storage_fixed_cost_power``
      - Fixed OPEX of :math:`s` [€/MW/yr]

    * - :math:`\eta_{a, i, s}`
      - ``storage_dissipation``
      - Dissipation losses over 1 hour [%]

    * - :math:`k^{in}_{s, i, r}`
      - ``storage_factor_in``
      - Charging factor for :math:`s` [%]

    * - :math:`k^{keep}_{s, i, r}`
      - ``storage_factor_keep``
      - Consumption factor to keep 1 MWh in :math:`s` [:math:`\text{h}^{-1}`]

    * - :math:`k^{out}_{s, i, r}`
      - ``storage_factor_out``
      - Discharging factor for :math:`s` [%]

    * - :math:`res_{s}`
      - ``storage_main_resource``
      - Main resource stored by :math:`s`

    * - :math:`l_{a, i, s}`
      - ``storage_life_span``
      - Life length of :math:`s` [year]

    * - :math:`p^{s, min}_{a, i, s}`
      - ``storage_power_capacity_investment_min``
      - Minimum storage power capacity [MW]

    * - :math:`p^{s, max}_{a, i, s}`
      - ``storage_power_capacity_investment_max``
      - Maximum storage power capacity [MW]

    * - :math:`s^{s, min}_{a, i, s}`
      - ``storage_energy_capacity_investment_min``
      - Minimum storage energy capacity [MWh]

    * - :math:`s^{s, max}_{a, i, s}`
      - ``storage_energy_capacity_investment_max``
      - Maximum storage energy capacity [MWh]


Transport Parameters
====================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`\varepsilon^{CO_2, fuel}_{y, l, \tau}`
      - ``transport_fuel_emission_factor``
      - :math:`\mathrm{CO_2}` emitted per MWh of fuel burnt by :math:`\tau` on link :math:`l` [t :math:`\mathrm{CO_2}/\text{MWh}`], seen by the carbon tax; counted in the arrival area. Leave at 0 if the supplier of the fuel already carries its emissions

    * - :math:`\varepsilon^{CO_2, fuel, tot}_{y, l, \tau}`
      - ``transport_fuel_total_emission_factor``
      - Same, seen by the carbon goals (``operation_total_carbon_emissions``). Leave at 0 if the supplier of the fuel already carries its emissions

    * - :math:`f_{\tau, m, r}`
      - ``transport_mode_factor``
      - MWh of resource :math:`r` that leave the "from" area per MWh of injected flow of :math:`\tau` in mode :math:`m` (default 0, ``nan`` reads as 0, values :math:`\geq 0`); the "to" area receives :math:`\eta` times that. A mode is defined when one of its factors is above 0, a technology is modal when it has a defined mode

    * - :math:`\rho^{sw, up}_{y, l, \tau}`
      - ``transport_mode_ramp_up``
      - Largest rise per hour, as a fraction of the capacity, of the difference between the flows of two modes (the first minus the second in the order of ``transport_mode``) [-]. ``nan``: no constraint

    * - :math:`\rho^{sw, down}_{y, l, \tau}`
      - ``transport_mode_ramp_down``
      - Largest fall per hour of the same difference [-]. ``nan``: no constraint. Give it the value of ``transport_mode_ramp_up`` when no asymmetry is wanted

    * - :math:`\gamma_{y, r, t}`
      - ``TODO``
      - Importation cost of :math:`r` in :math:`y` at :math:`t` from ROW [€/MWh]


Networks Parameters
====================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`\gamma^{imp}_{y, r, t}`
      - ``net_import_import_cost``
      - Importation cost of :math:`r` in :math:`y` at :math:`t` from ROW [€/MWh]

    * - :math:`\gamma^{exp}_{y, r, t}`
      - ``net_import_export_cost``
      - Exportation price of :math:`r` in :math:`y` at :math:`t` to ROW [€/MWh]

    * - :math:`\varepsilon^{CO_2}_{y, r, t}`
      - ``net_import_emission_factor``
      - Importation emission rate of :math:`r` in :math:`y` at :math:`t` from ROW [kg :math:`\mathrm{CO_2}`/MWh]

    * - :math:`\pi^{max, imp}_{y, r, t}`
      - ``net_import_max_yearly_energy_import``
      - Max yearly importation volume of :math:`r` in :math:`y` from ROW [MWh]

    * - :math:`\pi^{max, exp}_{y, r, t}`
      - ``net_import_max_yearly_energy_export``
      - Max yearly exportation volume of :math:`r` in :math:`y` to ROW [MWh]

    * - :math:`\varphi(t)`
      - ``turpe_calendar``
      - Matching key between operation hour and TURPE hour type :math:`h`

    * - :math:`\psi_{y, h}`
      - ``turpe_fixed_cost``
      - Fixed cost of withdrawal component of TURPE for :math:`h` [€/MW]

    * - :math:`\theta_{y, h}`
      - ``turpe_variable_cost``
      - Variable cost of withdrawal component of TURPE for :math:`h` [€/MWh]

Investment Variables
=====================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`\mathbf{P}^{c, inv}_{c, i, d}`
      - ``planning_conversion_power_capacity``
      - Capacity of :math:`c` invested for year :math:`i` decommissioned for year :math:`d` [MW]

    * - :math:`\mathbf{P}^{s, inv}_{s, i, d}`
      - ``Planning_storage_power_capacity``
      - Storage power capacity of :math:`s` invested for year :math:`i` decommissioned for year :math:`d` [MW]

    * - :math:`\mathbf{S}^{inv}_{s, i, d}`
      - ``Planning_storage_energy_capacity``
      - Storage energy capacity of :math:`s` invested for year :math:`i` decommissioned for year :math:`d` [MWh]

    * - :math:`\mathbf{P}^{rep}_{c_1, i_1, j, c, d}`
      - ``planning_retrofit_power_capacity``
      - Total retrofit power capacity from conversion technology :math:`c_1` invested in :math:`i_1` to conversion technology :math:`c` in retrofit year :math:`j` and operation in year :math:`y` [MW]

    * - :math:`\bar{P}^{c}_{y, c, i}`
      - ``operation_conversion_power_capacity``
      - Total capacity of :math:`c` invested for :math:`i` in operation in year :math:`y` [MW]

    * - :math:`\bar{P}^{s}_{y, s, i}`
      - ``operation_storage_power_capacity``
      - Total storage power capacity of :math:`s` invested for :math:`i` in operation in year :math:`y` [MW]

    * - :math:`\bar{S}_{y, s, i}`
      - ``operation_storage_energy_capacity``
      - Total storage energy capacity of :math:`s` invested for :math:`i` in operation in year :math:`y` [MWh]




Operation Variables
====================

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`\mathbf{P}^{c}_{y, t, c, i}`
      - ``operation_conversion_power``
      - Power of :math:`(c, i)` in :math:`y` at :math:`t` [MW]

    * - :math:`U^{net, c}_{y, t, r}`
      - ``operation_conversion_net_generation``
      - Resource :math:`r` net generation from conversion technologies in :math:`y` at :math:`t` [MWh]

    * - :math:`\mathbf{P}^{s, in}_{y, t, s, i}`
      - ``operation_storage_power_in``
      - Storage charging power of :math:`(s, i)` in :math:`y` at :math:`t` [MW]

    * - :math:`\mathbf{P}^{s, out}_{y, t, s, i}`
      - ``operation_storage_power_out``
      - Storage discharging power of :math:`(s, i)` in :math:`y` at :math:`t` [MW]

    * - :math:`\mathbf{S}_{y, t, s, i}`
      - ``operation_storage_level``
      - Amount of energy in :math:`(s, i)` in :math:`y` at :math:`t` [MWh]

    * - :math:`U^{net, s}_{y, t, r}`
      - ``operation_storage_net_generation``
      - Resource :math:`r` net generation from storage technologies in :math:`y` at :math:`t` [MWh]

    * - :math:`\mathbf{U}^{curt}_{y, t, r}`
      - ``operation_load_shedding_power``
      - Curtailed power for resource :math:`r` in :math:`y` at :math:`t` [MW] (energy per step: :math:`\Delta t_t` times this power)

    * - :math:`U^{spill}_{y, t, r}`
      - ``operation_spillage_power``
      - Resource spillage power for :math:`r` in :math:`y` at :math:`t` [MW] (energy per step: :math:`\Delta t_t` times this power)

    * - :math:`\mathbf{I}_{y, t, r}`
      - ``operation_net_import_import``
      - Importation of :math:`r` in :math:`y` at :math:`t` from ROW [MWh]

    * - :math:`\mathbf{E}_{y, t, r}`
      - ``operation_net_import_export``
      - Exportation of :math:`r` in :math:`y` at :math:`t` to ROW [MWh]

    * - :math:`I^{net}_{y, t, r}`
      - ``operation_net_import_net_generation``
      - Net imports from ROW [MWh]

    * - :math:`R_{y, t, r}`
      - ``operation_net_import_abs``
      - Absolute exchanges from and to ROW [MWh]

    * - :math:`\mathbf{CP}^{w}_{y, h}`
      - ``turpe_TODO !!``
      - Withdrawal contract power for electricity imports from ROW for :math:`h` [MW]

    * - :math:`\mathbf X_{y, t, l, \tau, m}`
      - ``operation_transport_mode_power_in``
      - Power injected at the "from" end of :math:`l` by a modal technology :math:`\tau` in mode :math:`m` [MW of flow]; the modes sum to ``operation_transport_power_in``

    * - :math:`E^{CO_2}_{y, t}`
      - ``operation_carbon_emissions``
      - :math:`\mathrm{CO_2}` emission at :math:`t` [kg :math:`\mathrm{CO_2}`]


Cost Variables
===============

.. tabularcolumns:: p{0.132\linewidth}p{0.434\linewidth}p{0.434\linewidth}
.. list-table::
    :header-rows: 1

    * - Symbol
      - POMMES
      - Description

    * - :math:`\mathcal{CAP}_{a, y}`
      - ``annualised_totex``
      - Annualised cost of capital of the system in :math:`y`

    * - :math:`\mathcal{FIX}_{a, y}`
      - included in operation costs
      - Fixed operation costs of the system in :math:`y`

    * - :math:`\mathcal{VAR}_{a, y}`
      - included operation _costs
      - Variable (proportional) operation costs of the system in :math:`y`

    * - :math:`\mathcal{A}^{var}_{a, y}`
      - sum of ``operation_load_shedding_costs`` and ``operation_spillage_costs``
      - Adequacy (curtailment and spillage) costs in :math:`y`

    * - :math:`\mathcal{C}^{cap}_{a, y}`
      - ``planning_conversion_costs``
      - Conversion annualised capital cost in :math:`y`

    * - :math:`\mathcal{C}^{fix}_{a, y}`
      - included in ``operation_conversion_costs``
      - Conversion fixed operation cost in :math:`y`

    * - :math:`\mathcal{C}^{var}_{a, y}`
      - included in ``operation_conversion_costs``
      - Conversion variable operation cost in :math:`y`

    * - :math:`\mathcal{S}^{cap}_{a, y}`
      - ``planning_storage_costs``
      - Storage annualised capital cost in :math:`y`

    * - :math:`\mathcal{S}^{fix}_{a, y}`
      - included in ``operation_storage_costs``
      - Storage fixed operation cost in :math:`y`

    * - :math:`\mathcal{I}^{net, var}_{a, y}`
      - ``operation_net_import_costs``
      - Net imports from ROW variable costs in :math:`y`

    * - :math:`\mathcal{R}^{rep}_{a, y}`
      - ``planning_retrofit_costs``
      - Retrofit annualised capital cost in :math:`y`


    * - :math:`\mathcal{T}^{w, fix}_{a, y}`
      - ``TODO``
      - Electricity withdrawal contract power related tax (TURPE) in :math:`y`

    * - :math:`\mathcal{T}^{w, var}_{a, y}`
      - ``TODO``
      - Electricity withdrawal proportional tax (TURPE) in :math:`y`
