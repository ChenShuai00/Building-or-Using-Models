"""Self-contained manuscript captions. Counts use LaTeX grouping in math mode."""


def count(value):
    return f"{int(value):,}".replace(",", "{,}")


def figure2(sizes):
    a, b, c = map(count, sizes)
    return (
        r"\caption[Compute provisioning, funding composition, and research activities (2020--2025)]{"
        r"\textbf{Compute provisioning, funding composition, and research activities in academic-involved AI papers, 2020--2025.} "
        r"\textbf{(a)} Annual shares of identifiable-provisioning papers "
        f"($N={a}$) across three mutually exclusive tiers of compute provisioning. "
        r"The tiers are hosted model APIs only, hybrid configurations (controllable compute plus hosted APIs), "
        r"and controllable compute only (local hardware, commercial cloud, or shared HPC). "
        r"\textbf{(b)} Shares disclosing each compute mode by funding sector among papers in (a) with "
        f"acknowledgments and valid funding labels ($N={b}$). The four funded groups can overlap. "
        r"The unfunded group is mutually exclusive. The darkest bars mark the highest shares among funded groups. "
        r"\textbf{(c)} Annual shares across the four non-mutually exclusive research activities "
        f"among papers with complete activity data ($N={c}$). "
        r"Dashed vertical lines between 2022 and 2023 mark the onset of broad foundation model diffusion.}"
        "\n" r"\label{fig:descriptive_trends}" "\n"
    )


def figure3(frames):
    a, b, _ = frames
    funded = count(a.loc[a.spec.eq("s2_funded_delivery"), "n"].iloc[0])
    monetary = count(a.loc[a.spec.eq("s2_full_body_monetary_total"), "n"].iloc[0])
    common = count(b.n.iloc[0])
    return (
        r"\caption{\textbf{Support modalities, industry coauthorship, and annual compute access.}" "\n"
        r"\textbf{(a)} Differences in shared HPC and commercial cloud use for in-kind-only and combined "
        f"support relative to monetary grants alone among funded papers ($N={funded}$). "
        "The filled blue circle in the bottom row shows the public-funding slope for shared HPC "
        f"among monetary-only papers ($N={monetary}$).\n"
        r"\textbf{(b)} Commercial cloud use across industry funding $\times$ coauthorship groups. "
        "Academic-only papers without industry funding form the reference group. "
        "Red circles indicate the two groups with industry funding, and gray circles indicate "
        "papers with industry coauthors but no industry funding. Filled circles show baseline "
        "estimates and open circles show modality-adjusted estimates.\n"
        r"\textbf{(c)} Annual conditional slopes for hosted APIs and commercial cloud without modality "
        "controls. Vertical dashed lines mark the 2022/2023 cutoff. "
        f"Panels~(b)--(c) use $N={common}$. "
        r"Estimates are in pp with two-way clustered 95\% CIs. "
        r"Full results appear in the supplementary material (Tables~S2--S4, S17).}"
        "\n" r"\label{fig:rq1_dynamics}" "\n"
    )


def figure4(models):
    full, within = (count(models.loc[s].n.iloc[0]) for s in ("main_configs", "frontier_configs"))
    return (
        r"\caption[Compute provisioning configurations and research activities]{"
        r"\textbf{Conditional differences in research activities across compute configurations.} "
        r"LPM estimates (pp) relative to local physical hardware only (dashed zero line) with two-way "
        r"clustered 95\% CIs. Hollow navy circles show the full academic identifiable-provisioning sample "
        f"($N={full}$). Filled crimson circles show foundation model topic papers "
        f"($N={within}$, omitted in panel~" r"\textbf{a}). "
        r"Configurations are paired without and with hosted model APIs on a shared horizontal scale per percentage point. "
        r"See Table~S6 for the full estimates.}"
        "\n" r"\label{fig:rq2_activities_forest}" "\n"
    )


def figure5(models, cells):
    from rq4_data import BASE, LOG, TOP, TRAIN, specs

    def sample(spec, outcome):
        return f"{models.at[(spec, outcome), 'n']:,}".replace(",", "{,}")

    first, *_, last = specs(2025)
    baseline = cells.at[(first, "cfg2", LOG), "estimate"]
    within_fm = cells.at[(last, "cfg2", LOG), "estimate"]
    return (
        r"\caption[Compute provisioning, training, and citations among publicly funded papers]"
        r"{\textbf{Compute provisioning, training, and citations among publicly funded papers.} "
        r"Both panels report adjusted differences relative to local physical hardware only (diamond at the origin in panel~a). "
        r"\textbf{(a)} For six configurations in 2020--2025 "
        f"($N={sample(BASE, TRAIN)}$), the horizontal axis shows the difference in the probability of training "
        "or fine-tuning a model (percentage points, pp). The vertical axis shows the difference in cumulative log citations (log points). "
        "The shaded box highlights hybrid configurations. Bubble area increases with positive differences "
        r"in the probability of ranking in the top 10\% by citations "
        f"($N={sample(BASE, TOP)}$). Nonpositive differences share the minimum bubble size. "
        r"Pale bubbles indicate that the 95\% confidence interval for this probability difference includes zero. "
        r"\textbf{(b)} Log citation differences for hosted model APIs only in the 2020--2025 and 2020--2024 publication windows "
        r"correspond to Table~\ref{tab:rq4_compute_citations}, Panel~B, columns~(1), (2), (3), and~(5). "
        f"For 2020--2025, the task-adjusted estimate among foundation model (FM) papers ({within_fm:.3f}, $N={sample(last, LOG)}$) "
        f"is {100*within_fm/baseline:.0f}\\% of the full-sample baseline estimate ({baseline:.3f}, $N={sample(first, LOG)}$). "
        r"Whiskers show pointwise 95\% confidence intervals clustered by venue $\times$ year and first-author institution. "
        r"See also supplementary Tables~S11--S12.}"
        "\n" r"\label{fig:rq4_tradeoffs}" "\n"
    )
