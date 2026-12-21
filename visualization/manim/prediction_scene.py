from manim import *


class F1PredictionScene(Scene):

    def construct(self):

        # ============================================================
        # GLOBAL STYLE
        # ============================================================

        self.camera.background_color = "#080B12"

        RED = "#E10600"
        PANEL = "#111722"
        PANEL_DARK = "#151B26"
        BORDER = "#394354"
        TEXT_GRAY = "#AEB7C5"
        BAR_BG = "#202936"

        # ============================================================
        # TITLE
        # ============================================================

        title = Text(
            "F1 WINNER PREDICTION",
            font_size=38,
            weight=BOLD,
        )

        subtitle = Text(
            "Machine Learning Race Analysis",
            font_size=20,
            color=TEXT_GRAY,
        )

        title.to_edge(UP, buff=0.25)

        subtitle.next_to(
            title,
            DOWN,
            buff=0.08,
        )

        self.play(
            FadeIn(title, shift=DOWN * 0.2),
            FadeIn(subtitle, shift=DOWN * 0.15),
        )

        # ============================================================
        # RACE INFORMATION
        # ============================================================

        race_name = Text(
            "AUSTRIAN GRAND PRIX",
            font_size=25,
            weight=BOLD,
        )

        season_text = Text(
            "F1 2026  •  PRE-RACE ANALYSIS",
            font_size=16,
            color=TEXT_GRAY,
        )

        race_group = VGroup(
            race_name,
            season_text,
        ).arrange(
            DOWN,
            buff=0.06,
        )

        race_group.next_to(
            subtitle,
            DOWN,
            buff=0.20,
        )

        self.play(
            FadeIn(race_group, shift=DOWN * 0.15)
        )

        # ============================================================
        # MAIN DASHBOARD POSITION
        # ============================================================

        dashboard_y = -1.05

        # ============================================================
        # LEFT — MODEL INPUTS
        # ============================================================

        inputs_title = Text(
            "MODEL INPUTS",
            font_size=21,
            weight=BOLD,
        )

        inputs_title.move_to(
            LEFT * 5.0 + UP * dashboard_y
        )

        self.play(
            FadeIn(inputs_title)
        )

        input_values = [
            "Driver Form",
            "Team Performance",
            "Grid Position",
            "Track Characteristics",
            "Historical Performance",
        ]

        input_group = VGroup()

        for value in input_values:

            box = RoundedRectangle(
                width=3.25,
                height=0.42,
                corner_radius=0.07,
                stroke_width=1.5,
                stroke_color=BORDER,
                fill_color=PANEL,
                fill_opacity=1,
            )

            label = Text(
                value,
                font_size=14,
            )

            label.move_to(box.get_center())

            input_group.add(
                VGroup(box, label)
            )

        input_group.arrange(
            DOWN,
            buff=0.08,
        )

        input_group.next_to(
            inputs_title,
            DOWN,
            buff=0.16,
        )

        self.play(
            LaggedStart(
                *[
                    FadeIn(
                        item,
                        shift=RIGHT * 0.15
                    )
                    for item in input_group
                ],
                lag_ratio=0.10,
            )
        )

        # ============================================================
        # CENTER — WINNER MODEL
        # ============================================================

        model_title = Text(
            "WINNER MODEL",
            font_size=21,
            weight=BOLD,
        )

        model_title.move_to(
            ORIGIN + UP * dashboard_y
        )

        self.play(
            FadeIn(model_title)
        )

        model_box = RoundedRectangle(
            width=3.25,
            height=1.35,
            corner_radius=0.14,
            stroke_width=2.5,
            stroke_color=RED,
            fill_color=PANEL_DARK,
            fill_opacity=1,
        )

        model_name = Text(
            "Random Forest",
            font_size=19,
            weight=BOLD,
        )

        model_desc = Text(
            "Winner Probability Model",
            font_size=13,
            color=TEXT_GRAY,
        )

        model_content = VGroup(
            model_name,
            model_desc,
        ).arrange(
            DOWN,
            buff=0.12,
        )

        model_content.move_to(
            model_box.get_center()
        )

        model_group = VGroup(
            model_box,
            model_content,
        )

        model_group.next_to(
            model_title,
            DOWN,
            buff=0.16,
        )

        self.play(
            FadeIn(model_group, scale=0.92)
        )

        # ============================================================
        # INPUT → MODEL ARROW
        # ============================================================

        input_arrow = Arrow(
            input_group.get_right(),
            model_group.get_left(),
            buff=0.18,
            stroke_width=2.5,
            color=TEXT_GRAY,
        )

        self.play(
            GrowArrow(input_arrow)
        )

        # ============================================================
        # RIGHT — PROBABILITIES
        # ============================================================

        probability_title = Text(
            "WIN PROBABILITY",
            font_size=21,
            weight=BOLD,
        )

        probability_title.move_to(
            RIGHT * 4.7 + UP * dashboard_y
        )

        self.play(
            FadeIn(probability_title)
        )

        # Temporary demonstration data.
        # Real WinnerPredictor values will replace this later.

        predictions = [
            ("VER", 0.348),
            ("NOR", 0.282),
            ("LEC", 0.174),
            ("PIA", 0.113),
            ("SAI", 0.083),
        ]

        probability_group = VGroup()

        max_bar_width = 2.65

        for driver, probability in predictions:

            driver_label = Text(
                driver,
                font_size=16,
                weight=BOLD,
            )

            background = RoundedRectangle(
                width=max_bar_width,
                height=0.24,
                corner_radius=0.04,
                stroke_width=0,
                fill_color=BAR_BG,
                fill_opacity=1,
            )

            foreground = RoundedRectangle(
                width=max_bar_width * probability,
                height=0.24,
                corner_radius=0.04,
                stroke_width=0,
                fill_color=RED,
                fill_opacity=1,
            )

            foreground.align_to(
                background,
                LEFT,
            )

            percentage = Text(
                f"{probability * 100:.1f}%",
                font_size=14,
            )

            driver_label.move_to(
                background.get_left() + LEFT * 0.35
            )

            percentage.next_to(
                background,
                RIGHT,
                buff=0.12,
            )

            row = VGroup(
                driver_label,
                background,
                foreground,
                percentage,
            )

            probability_group.add(row)

        probability_group.arrange(
            DOWN,
            buff=0.13,
        )

        probability_group.next_to(
            probability_title,
            DOWN,
            buff=0.18,
            aligned_edge=LEFT,
        )

        for row in probability_group:

            self.play(
                FadeIn(row[0]),
                GrowFromEdge(row[1], LEFT),
                GrowFromEdge(row[2], LEFT),
                FadeIn(row[3]),
                run_time=0.35,
            )

        # ============================================================
        # MODEL → RESULTS ARROW
        # ============================================================

        result_arrow = Arrow(
            model_group.get_right(),
            probability_group.get_left(),
            buff=0.18,
            stroke_width=2.5,
            color=TEXT_GRAY,
        )

        self.play(
            GrowArrow(result_arrow)
        )

        # ============================================================
        # PREDICTED WINNER
        # ============================================================

        winner_box = RoundedRectangle(
            width=4.4,
            height=1.18,
            corner_radius=0.14,
            stroke_width=2.5,
            stroke_color=RED,
            fill_color=PANEL_DARK,
            fill_opacity=1,
        )

        winner_label = Text(
            "PREDICTED WINNER",
            font_size=15,
            weight=BOLD,
        )

        winner_driver = Text(
            "VERSTAPPEN",
            font_size=27,
            weight=BOLD,
        )

        winner_probability = Text(
            "34.8% WIN PROBABILITY",
            font_size=16,
            color=TEXT_GRAY,
        )

        winner_content = VGroup(
            winner_label,
            winner_driver,
            winner_probability,
        ).arrange(
            DOWN,
            buff=0.06,
        )

        winner_content.move_to(
            winner_box.get_center()
        )

        winner_group = VGroup(
            winner_box,
            winner_content,
        )

        winner_group.to_edge(
            DOWN,
            buff=0.22,
        )

        # ============================================================
        # MODEL → WINNER
        # ============================================================

        winner_arrow = Arrow(
            model_group.get_bottom(),
            winner_group.get_top(),
            buff=0.12,
            stroke_width=2,
            color=TEXT_GRAY,
        )

        self.play(
            GrowArrow(winner_arrow)
        )

        self.play(
            FadeIn(
                winner_group,
                scale=0.92,
            ),
            run_time=0.8,
        )

        # ============================================================
        # FINAL EMPHASIS
        # ============================================================

        self.play(
            Indicate(
                winner_driver,
                scale_factor=1.12,
                color=RED,
            ),
            run_time=0.8,
        )

        self.wait(2)