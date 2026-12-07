from bricks2marble.tf import AnnotationHMM
from hidten import HMMMode
from hidten.tf import TFTransitioner


def _require_hidten_activation_api() -> None:
    """Raise if the installed hidten predates version 1.0.0.

    bricks2marble builds the restrictive HMM with log-probability
    transitions and sets `activation` on the transitioner. Older hidten
    versions ignore that attribute and build a wrong transition matrix
    without any error, so the reprediction would delete genes instead of
    repairing them."""
    if not hasattr(TFTransitioner, "activation_start"):
        raise RuntimeError(
            "The spliced-stop reprediction needs hidten >= 1.0.0, but the "
            "installed hidten lacks the transitioner activation API. Update "
            "hidten or run with --no_spliced_stop_reprediction."
        )


class HMMBlock(AnnotationHMM):
    def __init__(
        self,
        mode: HMMMode,
        parallel: int,
        training: bool,
        emitter_epsilon: float = 0.01,
        initial_exon_len: int = 200,
        initial_intron_len: int = 4500,
        initial_ir_len: int = 10000,
        no_spliced_stop: bool = False,
    ) -> None:
        if no_spliced_stop:
            _require_hidten_activation_api()
        self.mode = mode
        self.parallel = parallel
        self.training = training
        super().__init__(
            use_reverse_strand=False,
            emitter_eye=emitter_epsilon,
            train_emitter=False,
            initial_exon_len=initial_exon_len,
            initial_intron_len=initial_intron_len,
            initial_ir_len=initial_ir_len,
            transitioner_share_frames=False,
            transitioner_share_noncoding=False,
            train_transitions=False,
            train_start_dist=False,
            no_spliced_stop=no_spliced_stop,
        )

    def call(self, x, nuc):
        return super().call(
            x,
            nuc,
            mode=self.mode,
            parallel=self.parallel,
            training=self.training,
        )
