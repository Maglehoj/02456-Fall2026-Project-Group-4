"""Available model implementations."""

from models.atom_jepa import AtomJEPAModel
from models.baselines import FeatureModel
from models.molformer import MolformerModel
from models.chemberta import ChemBERTaModel

MODELS = {
    'atom_jepa': AtomJEPAModel,
    'features': FeatureModel,
    'molformer': MolformerModel,
    'chemberta': ChemBERTaModel,
}
