"""Diagnostic experiments for analyzing signal quality and theoretical properties."""

from .base import BaseExperiment
from ..data.factory import DataLoaderFactory
from ..oracles.factory import OracleFactory
from ..analysis.physics import GraphPhysics
import pandas as pd


class AutopsyExperiment(BaseExperiment):
    """Measures rank-degree and rank-homophily correlations to assess signal independence."""

    def setup(self):
        self.data, _ = DataLoaderFactory.load_dataset(self.args.dataset, self.config.DATA_DIR)
        self.oracle_rank = OracleFactory.create('stable_rank')
        self.oracle_deg = OracleFactory.create('importance')

    def run(self):
        print("[Autopsy] Analyzing signal...")
        ranks = self.oracle_rank.compute_complexity_scores(self.data)
        degrees = self.oracle_deg.compute_complexity_scores(self.data)
        homophily = GraphPhysics.compute_homophily(self.data)

        df = pd.DataFrame({
            'Rank': ranks.numpy(),
            'Degree': degrees.numpy(),
            'Homophily': homophily.cpu().numpy(),
        })

        corr_deg = df['Rank'].corr(df['Degree'])
        corr_hom = df['Rank'].corr(df['Homophily'])

        print(f"Dataset: {self.args.dataset}")
        print(f"Rank vs Degree:    r = {corr_deg:.4f}")
        print(f"Rank vs Homophily: r = {corr_hom:.4f}")

        verdict = "pass" if corr_deg < 0.9 else "fail (rank ~ degree)"
        print(f"Verdict: {verdict}")

        return {
            'correlation_degree': corr_deg,
            'correlation_homophily': corr_hom,
            'verdict': verdict,
        }
