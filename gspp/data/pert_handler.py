"""
Perturbation Handler Interface

Provides a composition-based pattern for perturbation-type-specific logic.
Each handler encapsulates type-specific logic; GeneticPertHandler is provided.
"""

from abc import ABC, abstractmethod
import scanpy as sc

from gspp.constants import GENE_NAME, CONDITION


class PerturbationHandler(ABC):
    """
    Base class for perturbation-type-specific logic.

    Usage:
        handler = GeneticPertHandler()
        pert_name = handler.pert_column_name
        adata = handler.process_dose_info(adata)
    """

    @property
    @abstractmethod
    def pert_column_name(self) -> str:
        """
        Column name for perturbation ID in adata.obs

        Returns:
            'gene_name' for genetic perturbations
        """
        pass

    def process_dose_info(self, adata: sc.AnnData) -> sc.AnnData:
        """
        Process dose information specific to this perturbation type.

        Different dose handling:
        - Genetic: typically single dose "1"

        Args:
            adata: AnnData object

        Returns:
            Modified adata with 'dose' column standardized
        """
        pass


class GeneticPertHandler(PerturbationHandler):
    """
    Handler for genetic perturbations (CRISPR, shRNA, etc).

    This is the default handler - genetic code stays in original files.
    """

    @property
    def pert_column_name(self) -> str:
        return GENE_NAME

    def process_dose_info(self, adata: sc.AnnData) -> sc.AnnData:
        """
        Process dose for genetic perturbations.

        Genetic perturbations typically don't have dose variation,
        so we set a default of "1" (for pert and explicit control, + separated) if not present.
        Generally thats "1+1" for "GENE+ctrl".
        """

        if "dose" not in adata.obs.columns:
            condition_lengths = adata.obs[CONDITION].str.split("+").apply(len)
            adata.obs["dose"] = condition_lengths.apply(lambda x: "+".join(["1"] * x))

        return adata


def create_handler() -> PerturbationHandler:
    """
    Factory function to create the perturbation handler.

    Returns:
        A GeneticPertHandler instance
    """
    return GeneticPertHandler()
