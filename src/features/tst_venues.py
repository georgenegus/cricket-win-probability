"""
Test grounds and their host countries (test_match_win_predictor_plan.md, Phase 3).

A checked table rather than EloEngine's T20 city map, which misses 106 real Test hosts: most of
Sri Lanka's grounds are unmapped, and Queen's Park Oval matches England through the word "Oval".
It also merges renamed grounds, so a venue's history isn't split across its names.

Grounds that were rebuilt or replaced on a different site stay separate (Jade Stadium vs Hagley
Oval, WACA vs Perth Stadium, the two Nagpur grounds).
"""
from typing import Optional

UAE = "United Arab Emirates"

# host country -> ground -> every name Cricsheet uses for it
_GROUNDS = {
    "Australia": {
        "Adelaide Oval": ["Adelaide Oval"],
        "Bellerive Oval": ["Bellerive Oval, Hobart"],
        "The Gabba": ["Brisbane Cricket Ground"],
        "Great Barrier Reef Arena": ["Great Barrier Reef Arena, Mackay"],
        "Manuka Oval": ["Manuka Oval, Canberra"],
        "Marrara Oval": ["Marrara Cricket Ground, Darwin"],
        "Melbourne Cricket Ground": ["Melbourne Cricket Ground"],
        "Perth Stadium": ["Perth Stadium"],
        "Sydney Cricket Ground": ["Sydney Cricket Ground"],
        "WACA": ["WACA, Perth"],
    },
    "England": {
        "Edgbaston": ["Edgbaston"],
        "Headingley": ["Headingley"],
        "Lord's": ["Lord's"],
        "Old Trafford": ["Old Trafford"],
        "Riverside": ["Riverside Ground, Chester-le-Street"],
        "Sophia Gardens": ["Sophia Gardens, Cardiff"],
        "The Oval": ["The Oval"],
        "Rose Bowl": ["The Rose Bowl, Southampton"],
        "Trent Bridge": ["Trent Bridge"],
    },
    "India": {
        "ACA-VDCA Stadium": ["Andhra Cricket Association-Visakhapatnam District Cricket Association Stadium, Visakhapatnam"],
        "Arun Jaitley Stadium": ["Arun Jaitley Stadium", "Feroz Shah Kotla, Delhi"],
        "Barsapara Stadium": ["Barsapara Cricket Stadium, Guwahati"],
        "Brabourne Stadium": ["Brabourne Stadium, Mumbai"],
        "Eden Gardens": ["Eden Gardens, Kolkata"],
        "Green Park": ["Green Park, Kanpur"],
        "HPCA Stadium": ["Himachal Pradesh Cricket Association Stadium, Dharamsala"],
        "Holkar Stadium": ["Holkar Cricket Stadium, Indore"],
        "JSCA Stadium": ["JSCA International Stadium Complex, Ranchi"],
        "M Chinnaswamy Stadium": ["M Chinnaswamy Stadium, Bangalore", "M Chinnaswamy Stadium, Bengaluru"],
        "MA Chidambaram Stadium": ["MA Chidambaram Stadium"],
        "MCA Stadium Pune": ["Maharashtra Cricket Association Stadium, Pune"],
        "Narendra Modi Stadium": ["Narendra Modi Stadium, Ahmedabad", "Sardar Patel Stadium, Motera, Ahmedabad"],
        "Niranjan Shah Stadium": ["Niranjan Shah Stadium, Rajkot", "Saurashtra Cricket Association Stadium, Rajkot"],
        "IS Bindra Stadium": ["Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh",
                              "Punjab Cricket Association Stadium, Mohali, Chandigarh"],
        "Rajiv Gandhi Stadium": ["Rajiv Gandhi International Stadium, Uppal"],
        "VCA Ground": ["Vidarbha Cricket Association Ground, Nagpur"],
        "VCA Stadium Jamtha": ["Vidarbha Cricket Association Stadium, Jamtha, Nagpur"],
        "Wankhede Stadium": ["Wankhede Stadium, Mumbai"],
    },
    "New Zealand": {
        "Basin Reserve": ["Basin Reserve, Wellington"],
        "Bay Oval": ["Bay Oval, Mount Maunganui"],
        "Eden Park": ["Eden Park, Auckland"],
        "Hagley Oval": ["Hagley Oval, Christchurch"],
        "Jade Stadium": ["Jade Stadium, Christchurch"],
        "McLean Park": ["McLean Park, Napier"],
        "Seddon Park": ["Seddon Park, Hamilton"],
        "University Oval": ["University Oval, Dunedin"],
    },
    "South Africa": {
        "Kingsmead": ["Kingsmead, Durban"],
        "Mangaung Oval": ["Mangaung Oval, Bloemfontein"],
        "Newlands": ["Newlands, Cape Town"],
        "Senwes Park": ["Senwes Park, Potchefstroom"],
        "St George's Park": ["St George's Park, Gqeberha", "St George's Park, Port Elizabeth"],
        "SuperSport Park": ["SuperSport Park, Centurion"],
        "Wanderers": ["Wanderers Stadium, Johannesburg"],
    },
    "West Indies": {
        "Antigua Recreation Ground": ["Antigua Recreation Ground, St John's"],
        "Arnos Vale": ["Arnos Vale Ground, Kingstown"],
        "Daren Sammy Stadium": ["Beausejour Stadium, Gros Islet, St Lucia",
                                "Darren Sammy National Cricket Stadium, Gros Islet, St Lucia"],
        "Brian Lara Stadium": ["Brian Lara Stadium, Tarouba, Trinidad"],
        "Kensington Oval": ["Kensington Oval"],
        "National Stadium Grenada": ["National Cricket Stadium, St George's, Grenada"],
        "Providence Stadium": ["Providence Stadium, Guyana"],
        "Queen's Park Oval": ["Queen's Park Oval, Port of Spain, Trinidad"],
        "Sabina Park": ["Sabina Park"],
        "Sir Vivian Richards Stadium": ["Sir Vivian Richards Stadium, North Sound, Antigua"],
        "Warner Park": ["Warner Park, St Kitts"],
        "Windsor Park": ["Windsor Park, Roseau"],
    },
    "Bangladesh": {
        "Bangabandhu Stadium": ["Bangabandhu National Stadium, Dhaka"],
        "MA Aziz Stadium": ["Bir Shrestha Shahid Ruhul Amin Stadium, Chittagong", "Chittagong Stadium"],
        "Zahur Ahmed Chowdhury Stadium": ["Bir Sreshtho Flight Lieutenant Matiur Rahman Stadium, Chattogram",
                                          "Zahur Ahmed Chowdhury Stadium, Chattogram",
                                          "Zahur Ahmed Chowdhury Stadium, Chittagong"],
        "Fatullah Stadium": ["Khan Shaheb Osman Ali Stadium, Fatullah", "Narayanganj Osmani Stadium, Fatullah"],
        "Shaheed Chandu Stadium": ["Shaheed Chandu Stadium, Bogra"],
        "Sheikh Abu Naser Stadium": ["Sheikh Abu Naser Stadium, Khulna"],
        "Shere Bangla Stadium": ["Shere Bangla National Stadium, Mirpur"],
        "Sylhet Stadium": ["Sylhet International Cricket Stadium"],
    },
    "Pakistan": {
        "Gaddafi Stadium": ["Gaddafi Stadium, Lahore"],
        "Iqbal Stadium": ["Iqbal Stadium, Faisalabad"],
        "Multan Stadium": ["Multan Cricket Stadium"],
        "National Stadium Karachi": ["National Bank Cricket Arena, Karachi", "National Stadium, Karachi"],
        "Rawalpindi Stadium": ["Rawalpindi Cricket Stadium"],
    },
    "Sri Lanka": {
        "Asgiriya Stadium": ["Asgiriya Stadium, Kandy"],
        "Galle Stadium": ["Galle International Stadium"],
        "P Saravanamuttu Stadium": ["P Saravanamuttu Stadium, Colombo"],
        "Pallekele Stadium": ["Pallekele International Cricket Stadium"],
        "R Premadasa Stadium": ["R Premadasa Stadium, Colombo"],
        "Sinhalese Sports Club": ["Sinhalese Sports Club Ground"],
    },
    "Zimbabwe": {
        "Harare Sports Club": ["Harare Sports Club"],
        "Queens Sports Club": ["Queens Sports Club, Bulawayo"],
    },
    "Ireland": {
        "Stormont": ["Civil Service Cricket Club, Stormont, Belfast"],
        "Malahide": ["Malahide Cricket Ground, Dublin"],
    },
    UAE: {
        "Dubai International Stadium": ["Dubai International Cricket Stadium"],
        "Sharjah Stadium": ["Sharjah Cricket Stadium"],
        "Sheikh Zayed Stadium": ["Sheikh Zayed Stadium, Abu Dhabi"],
    },
}

_VENUE_TO_GROUND = {raw: (ground, country) for country, grounds in _GROUNDS.items()
                    for ground, names in grounds.items() for raw in names}


def ground_of(venue: str) -> Optional[str]:
    """Canonical ground name, or None for a venue not in the table yet."""
    hit = _VENUE_TO_GROUND.get(venue)
    return hit[0] if hit else None


def country_of(venue: str) -> Optional[str]:
    """Country the ground is in, or None for a venue not in the table yet."""
    hit = _VENUE_TO_GROUND.get(venue)
    return hit[1] if hit else None


def home_sides(venue: str, team_1: str, team_2: str) -> tuple:
    """(home_team, adopted_home_team), either or both None.

    home_team: the side whose country the ground is in. None at a neutral Test (the WTC Finals,
    Pakistan v Australia in England in 2010) and at an unknown venue.
    adopted_home_team: Pakistan at a UAE ground, where it played its home Tests from 2010 to
    2019. Kept separate because a borrowed home is not the same advantage as a real one.
    """
    country = country_of(venue)
    if country == UAE:
        return None, "Pakistan" if "Pakistan" in (team_1, team_2) else None
    return (country if country in (team_1, team_2) else None), None
