Base opinion model
==================

Class
-----
.. autoclass:: friedkin_johnsen.opinion_models.base_model.OpinionModel
   :members:
   :exclude-members: _abc_impl, _evolve, eigenvalues, convergence_rate
   :show-inheritance:
   :member-order: groupwise

Methods
-------
.. automethod:: friedkin_johnsen.opinion_models.base_model.OpinionModel.simulate

.. autoproperty:: friedkin_johnsen.opinion_models.base_model.OpinionModel.eigenvalues
   :no-index:

.. rubric:: Abstract Methods

.. automethod:: friedkin_johnsen.opinion_models.base_model.OpinionModel.calculate_limit_solution

.. automethod:: friedkin_johnsen.opinion_models.base_model.OpinionModel.is_convergent

.. autoproperty:: friedkin_johnsen.opinion_models.base_model.OpinionModel.convergence_rate
   :no-index:

