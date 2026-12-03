"""Train one independent frequency-conditioned PCHNO surrogate."""

from pchno.resources import bootstrap_threads


def main():
    bootstrap_threads()
    from pchno.training import training_mainline_cli

    training_mainline_cli()


if __name__ == "__main__":
    main()
