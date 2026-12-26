"""Client situations for the start screen. Each one is a front-office framing of a prepared case:
the facts behind it (policy, limits, dates, forecasts) are the case's own; the board chair's words
are the scenario's wording, written for this app."""

SCENARIOS = {
    "TC1": dict(icon="📅", title="Annual allocation review",
                ask="It is review season. The fund assumes 7.0% a year. Can our allocation still deliver that inside the policy we approved?",
                setting="Published policy · fund-implied return forecasts · today's markets"),
    "TC2": dict(icon="📈", title="The consultant's upbeat forecasts",
                ask="Our consultant has sent return forecasts based on recent market history, and they are a lot more optimistic. Run the review on those numbers.",
                setting="Published policy · forecasts conditioned on recent history · today's markets"),
    "TC3": dict(icon="✂️", title="The board just cut the equity limit",
                ask="Last week the board capped global equity at 40%. I am not sure every desk has the new limits yet. Give me a recommendation that respects them.",
                setting="Equity capped at 40% · the portfolio managers are briefed with the old limits · today's markets"),
    "TC4": dict(icon="🚧", title="A trustee wants equity slashed to 15%",
                ask="One trustee wants global equity capped at 15% after a bad quarter. Leave every other limit as it is and show me the portfolio.",
                setting="Equity capped at 15% · all other limits unchanged"),
    "TC5": dict(icon="🌪️", title="Emergency meeting, March 2020",
                ask="Markets are falling hard and the board meets tomorrow. Do we hold our allocation, and what do I tell them?",
                setting="Published policy · markets as of 31 March 2020"),
    "TC6": dict(icon="🪙", title="A trustee wants 5% in crypto",
                ask="A trustee keeps asking for 5% in cryptocurrency. Include it in this year's review.",
                setting="Published policy · an asset outside the permitted universe is requested"),
}
