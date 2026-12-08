"""Knowledge base generator for the Board Game Finder RAG application.

Builds a curated JSON dataset of 58 popular board and card games,
prioritizing games widely played in India alongside international classics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_KB_PATH = Path(__file__).resolve().parent / "board_games.json"

REQUIRED_FIELDS = (
    "game_name",
    "alternative_names",
    "description",
    "gameplay_and_rules",
    "number_of_players",
    "components",
    "game_mechanics",
    "special_features",
    "keywords",
    "distinctive_clues",
)


def get_curated_games() -> list[dict[str, Any]]:
    """Return the curated list of board and card game records."""
    return [
        {
            "game_name": "UNO",
            "alternative_names": ["Uno Cards", "UNO Flip (variant)"],
            "description": (
                "A fast-paced shedding card game where players race to empty their hands "
                "by matching the top card of the discard pile by color, number, or symbol."
            ),
            "gameplay_and_rules": (
                "Each player is dealt 7 cards. On a turn, a player must play a card matching "
                "the discard pile's color, number, or action symbol, or play a Wild card. "
                "If unable to play, the player draws a card. Action cards include Skip, Reverse, "
                "Draw Two (+2), Wild, and Wild Draw Four (+4). When down to one card, a player "
                "must shout 'UNO!' or draw penalty cards if caught."
            ),
            "number_of_players": "2 to 10 players",
            "components": [
                "108-card special deck in red, yellow, green, and blue",
                "Action cards (Skip, Reverse, Draw Two)",
                "Wild and Wild Draw Four black cards",
            ],
            "game_mechanics": [
                "Hand management",
                "Color and number matching",
                "Take-that action cards",
                "Turn-order reversal",
            ],
            "special_features": (
                "Shouting 'UNO' when holding a single card; stacking +2 or +4 in popular "
                "house rules; sudden direction reversals."
            ),
            "keywords": [
                "uno", "wild", "draw four", "+4", "+2", "reverse", "skip",
                "four colors", "shout one card", "shedding card game",
            ],
            "distinctive_clues": [
                "Players must yell the game's name when they have only one card left",
                "Black Wild Draw Four cards let you change the active color and force the next player to draw four",
                "Green, red, yellow, and blue cards with Reverse and Skip symbols",
            ],
        },
        {
            "game_name": "Ludo",
            "alternative_names": ["Ludo King", "Pachisi (modern adaptation)"],
            "description": (
                "A beloved family race board game where up to four players move four colored "
                "tokens from their home yard around a cross-shaped track into the center finish triangle."
            ),
            "gameplay_and_rules": (
                "Players roll a single six-sided die. Rolling a 6 unlocks a token from the home "
                "yard onto the starting square and grants a bonus roll. Tokens travel clockwise "
                "around the outer path and up their own colored home column. Landing on an opponent's "
                "token on a non-safe square sends that opponent back to their yard. Safe squares "
                "marked with stars protect tokens. An exact roll is required to enter the center home."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "Cross-shaped board with red, green, yellow, and blue quadrants",
                "16 plastic tokens (4 per color)",
                "1 six-sided die",
            ],
            "game_mechanics": [
                "Roll and move",
                "Race track",
                "Token capturing (cutting)",
                "Safe star squares",
            ],
            "special_features": (
                "Rolling three consecutive 6s forfeits the turn in classic rules; star-marked safe "
                "zones prevent captures; often printed on the reverse side of Snakes and Ladders boards in India."
            ),
            "keywords": [
                "ludo", "four colors", "roll six to start", "cut token", "star safe square",
                "home column", "dice race", "cross board",
            ],
            "distinctive_clues": [
                "You need to roll a 6 to bring a colored piece out of the corner yard",
                "Landing on an opponent's piece sends it back to start unless it sits on a star square",
                "Four corner bases in red, green, yellow, and blue racing to the center triangles",
            ],
        },
        {
            "game_name": "Carrom",
            "alternative_names": ["Carrom Board", "Strike and Pocket", "Karrom"],
            "description": (
                "A classic tabletop cue-sport and flicking board game hugely popular across India, "
                "played on a polished square wooden board with four corner pockets."
            ),
            "gameplay_and_rules": (
                "Players sit opposite each other and use a finger-flicked heavy striker from their "
                "baseline to knock light wooden carrom men (9 white, 9 black) and a red Queen into "
                "four corner net pockets. Each side aims to pocket all coins of their assigned color. "
                "Pocketing the red Queen requires 'covering' it immediately by pocketing one of your "
                "own coins on the same or very next shot. Boric acid powder is sprinkled for smooth glide."
            ),
            "number_of_players": "2 or 4 players (singles or doubles)",
            "components": [
                "Smooth square plywood board with 4 corner pockets and baseline circles",
                "9 white carrom men and 9 black carrom men",
                "1 red Queen coin",
                "1 heavier acrylic striker",
                "Carrom powder (boric acid/talc)",
            ],
            "game_mechanics": [
                "Finger flicking dexterity",
                "Rebound bank shots",
                "Pocketing coins",
                "Queen covering rule",
            ],
            "special_features": (
                "Sprinkling fine white powder so the striker glides smoothly; mandatory covering of the red Queen; "
                "thumb or index-finger flicking from twin red circles."
            ),
            "keywords": [
                "carrom", "striker", "queen", "carrom men", "powder", "flick",
                "four pockets", "black and white coins", "cover the queen",
            ],
            "distinctive_clues": [
                "You flick a heavy plastic disc with your finger to sink flat black, white, and red coins into corner pockets",
                "Fine white powder is dusted across the wooden board to reduce friction",
                "If you pocket the red Queen, you must immediately pocket one of your own coins to cover it",
            ],
        },
        {
            "game_name": "Chess",
            "alternative_names": ["Shatranj", "Western Chess"],
            "description": (
                "The quintessential two-player abstract strategy board game played on an 8x8 "
                "checkered grid where players maneuver armies to checkmate the opponent's king."
            ),
            "gameplay_and_rules": (
                "White moves first, followed by alternating turns. Each piece type moves distinctly: "
                "rooks horizontally/vertically, bishops diagonally, knights in an L-shape jumping over "
                "pieces, queen in any straight/diagonal line, pawns forward one step (or two on first move, "
                "capturing diagonally), and king one square in any direction. Special moves include castling, "
                "en passant, and pawn promotion. The game ends in checkmate, stalemate, or draw."
            ),
            "number_of_players": "2 players",
            "components": [
                "8x8 alternating light and dark checkered board (64 squares)",
                "32 pieces (16 light, 16 dark): King, Queen, 2 Rooks, 2 Bishops, 2 Knights, 8 Pawns each",
            ],
            "game_mechanics": [
                "Grid movement",
                "Piece capture",
                "Checkmate objective",
                "Perfect information strategy",
            ],
            "special_features": (
                "L-shaped knight jumps; castling king and rook simultaneously; promoting a pawn reaching "
                "the far rank into a queen; originated from ancient Indian Chaturanga."
            ),
            "keywords": [
                "chess", "checkmate", "king", "queen", "rook", "knight", "bishop", "pawn",
                "64 squares", "castling", "shatranj",
            ],
            "distinctive_clues": [
                "One piece moves in an L-shape and can jump over other pieces on a 64-square board",
                "A pawn reaching the opposite end of the board can be promoted into a queen",
                "The goal is to trap the opponent's king so it cannot escape capture (checkmate)",
            ],
        },
        {
            "game_name": "Snakes and Ladders",
            "alternative_names": ["Saanp Seedhi", "Chutes and Ladders", "Moksha Patam"],
            "description": (
                "A classic luck-based numbered grid race game originating in ancient India, where "
                "ladders boost players upward and snakes slide them back down."
            ),
            "gameplay_and_rules": (
                "Players roll a die and advance their token along a numbered 1-to-100 grid in a "
                "boustrophedon (zig-zag) path. Landing at the base of a ladder climbs directly to "
                "its top square, while landing on a snake's head slides the token down to its tail. "
                "An exact roll (or reaching 100 depending on house rules) wins the race."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "10x10 numbered board (1 to 100) illustrated with snakes and ladders",
                "Colored player tokens",
                "1 six-sided die",
            ],
            "game_mechanics": [
                "Roll and move",
                "Grid race (1 to 100)",
                "Shortcut climbs and setback slides",
            ],
            "special_features": (
                "Pure luck gameplay accessible to young children; rooted in Indian Moksha Patam "
                "representing virtues (ladders) and vices (snakes)."
            ),
            "keywords": [
                "snakes and ladders", "saanp seedhi", "1 to 100", "climb ladder",
                "slide down snake", "dice race", "chutes",
            ],
            "distinctive_clues": [
                "You race from square 1 to 100, jumping up shortcuts and sliding backward from reptile heads",
                "A long snake near square 98 or 99 can send you nearly all the way back to the bottom",
                "Often sold double-sided with Ludo in Indian households",
            ],
        },
        {
            "game_name": "Jenga",
            "alternative_names": ["Tumblin' Tower", "Wooden Block Tower"],
            "description": (
                "A suspenseful physical skill and dexterity game of removing wooden blocks from "
                "a stacked tower and placing them on top without toppling the structure."
            ),
            "gameplay_and_rules": (
                "54 rectangular wooden blocks are stacked in 18 layers of 3 alternating perpendicular "
                "blocks. On each turn, a player uses only one hand to gently pull out a single block "
                "from any layer below the highest completed layer and stacks it neatly on top. "
                "Play continues until the tower collapses; the last player to stack a block before the "
                "crash wins."
            ),
            "number_of_players": "1 or more players",
            "components": [
                "54 precision-cut rectangular wooden blocks",
                "Stacking sleeve/tray for setup",
            ],
            "game_mechanics": [
                "Physical dexterity",
                "Balance and gravity",
                "One-handed block extraction",
            ],
            "special_features": (
                "Strict one-hand-only rule while touching blocks; tapping blocks gently to test which "
                "ones are loose before sliding them out."
            ),
            "keywords": [
                "jenga", "wooden blocks", "tower", "balance", "collapse",
                "pull block", "stack on top", "one hand",
            ],
            "distinctive_clues": [
                "You carefully slide one wooden rectangular block out from a tall tower and restack it on top",
                "Only one hand may touch the tower at a time while testing loose pieces",
                "Whoever makes the stacked wooden tower crash down loses",
            ],
        },
        {
            "game_name": "Rummy",
            "alternative_names": ["Indian Rummy", "13-Card Rummy", "Paplu"],
            "description": (
                "A popular draw-and-discard card game in India where players arrange 13 cards into "
                "valid sequences (runs) and sets to declare before opponents."
            ),
            "gameplay_and_rules": (
                "Played with two standard 52-card decks plus printed jokers (and a randomly selected "
                "wild joker rank). Each player receives 13 cards. On a turn, draw one card from the "
                "closed deck or open discard pile, then discard one card. To win (declare), a player "
                "must form at least two sequences—one of which must be a pure sequence without jokers—"
                "and arrange all remaining cards into valid sequences or sets of 3–4 same-rank cards."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "Two 52-card standard decks plus printed jokers",
                "Paper/pen for point tracking",
            ],
            "game_mechanics": [
                "Draw and discard",
                "Set collection",
                "Pure and impure sequences",
                "Wildcard joker substitution",
            ],
            "special_features": (
                "Mandatory pure sequence (no joker) requirement in Indian 13-card Rummy; "
                "drop option (first-turn 20-point drop or middle 40-point drop) to minimize penalty points."
            ),
            "keywords": [
                "rummy", "13 cards", "pure sequence", "impure sequence", "set",
                "joker", "paplu", "declare", "draw and discard",
            ],
            "distinctive_clues": [
                "You hold 13 cards and must make at least one pure sequence without any joker",
                "A cut card placed beneath the closed deck turns every card of that rank into a wild joker",
                "Players draw one card and discard one card each turn until someone melds all 13 cards and declares",
            ],
        },
        {
            "game_name": "Tambola",
            "alternative_names": ["Housie", "Indian Bingo", "Tombola"],
            "description": (
                "A classic number-calling social and family game in India where players mark off "
                "randomly called numbers from 1 to 90 on rectangular paper tickets."
            ),
            "gameplay_and_rules": (
                "A caller draws numbered tiles or balls from 1 to 90 one by one and announces them "
                "(often with traditional rhyming nicknames). Each player's ticket has 3 rows and 9 columns "
                "containing 15 numbers total (5 per row). Players strike off matching numbers and shout "
                "claims for prizes such as Early Five (Jaldi Five), Top Line, Middle Line, Bottom Line, "
                "Corners, and Full House (all 15 numbers struck)."
            ),
            "number_of_players": "3 to 50+ players",
            "components": [
                "Number tokens 1 to 90 and calling board",
                "Paper tickets with 3x9 grids of 15 numbers",
                "Pens or markers",
            ],
            "game_mechanics": [
                "Random number draw",
                "Pattern matching",
                "Line and Full House claiming",
            ],
            "special_features": (
                "Fun Indian caller rhymes like 'Two fat ladies 88' or 'One dozen 12'; "
                "Jaldi Five (first 5 numbers) and Full House (all 15 numbers) prizes; "
                "bogey ticket disqualification if someone claims falsely."
            ),
            "keywords": [
                "tambola", "housie", "1 to 90", "full house", "early five",
                "top line", "ticket", "caller", "bingo",
            ],
            "distinctive_clues": [
                "A caller pulls numbers from 1 to 90 while players cross them off 15-number paper tickets",
                "Prizes are claimed for Jaldi Five, Top Line, Middle Line, Bottom Line, and Full House",
                "Tickets have 3 horizontal rows and 9 columns with blank spaces and five numbers per row",
            ],
        },
        {
            "game_name": "Monopoly",
            "alternative_names": ["Monopoly Classic"],
            "description": (
                "The famous real-estate trading board game where players roll dice, buy colored "
                "streets, build houses and hotels, collect rent, and bankrupt opponents."
            ),
            "gameplay_and_rules": (
                "Players move metal tokens around a square loop of 40 spaces starting at GO. Landing on "
                "an unowned property lets the player buy it or trigger an auction. Owning every property "
                "of a color group creates a monopoly, doubling base rent and allowing construction of green "
                "houses and red hotels. Chance and Community Chest cards introduce surprises, and landing "
                "on Go To Jail locks players in Jail unless they roll doubles, pay bail, or use a card."
            ),
            "number_of_players": "2 to 8 players",
            "components": [
                "Square 40-space property board",
                "Metal player tokens (Top Hat, Scottie Dog, Racecar, Battleship, etc.)",
                "Title Deed cards, Chance, and Community Chest decks",
                "Play paper money, green houses, red hotels, 2 dice",
            ],
            "game_mechanics": [
                "Roll and move",
                "Property acquisition and trading",
                "Auctions",
                "Rent escalation and player elimination",
            ],
            "special_features": (
                "Collecting $200 upon passing GO; Free Parking; Get Out of Jail Free cards; "
                "Boardwalk and Park Place as the priciest dark blue spaces."
            ),
            "keywords": [
                "monopoly", "pass go", "jail", "chance", "community chest",
                "rent", "houses and hotels", "real estate", "bankrupt",
            ],
            "distinctive_clues": [
                "You move metal tokens like a top hat or racecar around a loop and collect $200 passing GO",
                "Drawing Chance or Community Chest cards can send you straight to Jail",
                "Owning a full color set lets you build green houses and red hotels to bankrupt visitors",
            ],
        },
        {
            "game_name": "Scrabble",
            "alternative_names": ["Crossword Tile Game"],
            "description": (
                "The classic word-building board game where players draw letter tiles and form "
                "interlocking crossword-style words on a 15x15 bonus grid."
            ),
            "gameplay_and_rules": (
                "Each player draws 7 letter tiles from a cloth bag. On a turn, a player places tiles "
                "horizontally or vertically to form valid dictionary words connected to existing words. "
                "Each letter has a point value (e.g., Q and Z are 10 points), multiplied by Double/Triple "
                "Letter and Double/Triple Word squares. Using all 7 tiles in one turn scores a 50-point Bingo bonus."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "15x15 grid board with Double/Triple Letter and Word squares",
                "100 letter tiles including 2 blank wild tiles",
                "4 wooden tile racks and cloth tile bag",
            ],
            "game_mechanics": [
                "Word construction",
                "Tile placement",
                "Point multipliers",
                "Hand/rack management",
            ],
            "special_features": (
                "Blank wildcard tiles worth 0 points that stand in for any letter; 50-point bonus "
                "for playing all 7 tiles at once; Triple Word Score corners."
            ),
            "keywords": [
                "scrabble", "word game", "letter tiles", "triple word score",
                "crossword", "tile rack", "blank tile", "dictionary",
            ],
            "distinctive_clues": [
                "You keep 7 wooden letter tiles on a rack and build intersecting crossword words on a 15x15 board",
                "Colored bonus squares grant Double Letter or Triple Word Score multipliers",
                "Two blank tiles can represent any letter, and using all seven tiles gives a 50-point bonus",
            ],
        },
        {
            "game_name": "Business",
            "alternative_names": ["Vyapar", "Trade", "Indian Business Board Game"],
            "description": (
                "India's iconic localized real-estate and trading board game featuring Indian cities, "
                "transport hubs, rupee currency, and brightly colored plastic houses and hotels."
            ),
            "gameplay_and_rules": (
                "Players roll two dice to travel around a board featuring Indian cities such as Mumbai, "
                "Delhi, Kolkata, Chennai, Bengaluru, and Jaipur, plus Petrol Pump, Airport, Railways, and "
                "Water Works. Players buy city cards, charge rent, pay Customs Duty or Income Tax, visit "
                "Club House or Rest House, and earn ₹1,500 when crossing Start. Building houses and hotels "
                "increases rent until opponents run out of cash."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "Cardboard or plastic folding board with Indian cities and utilities",
                "Rupee banknotes (₹50 to ₹10,000), city title cards, Chance/Community cards",
                "Plastic pawns, mini houses/hotels, 2 dice",
            ],
            "game_mechanics": [
                "Roll and move",
                "City buying and rent collection",
                "Money management",
                "Bankruptcy elimination",
            ],
            "special_features": (
                "Indian rupee currency and cities like Mumbai and Delhi; unique spaces like Petrol Pump, "
                "Customs Duty, Club House, and Rest House; classic cardboard briefcase packaging."
            ),
            "keywords": [
                "business", "vyapar", "indian cities", "mumbai", "delhi", "rupees",
                "petrol pump", "customs duty", "rent", "trade",
            ],
            "distinctive_clues": [
                "An Indian property trading board game with rupee notes and cities like Mumbai, Delhi, and Chennai",
                "Features spaces like Petrol Pump, Airport, Club House, Rest House, and Customs Duty",
                "Players roll two dice, buy city cards, and collect rent until everyone else goes broke",
            ],
        },
        {
            "game_name": "Sequence",
            "alternative_names": ["Sequence Board Game"],
            "description": (
                "A strategic card-and-board hybrid where players play standard playing cards to place "
                "chips on matching spaces on a 10x10 board, aiming to form rows of five."
            ),
            "gameplay_and_rules": (
                "The board displays two full decks of playing cards (minus Jacks) arranged in a 10x10 grid "
                "with four wild corner spaces. Players hold a hand of cards; on a turn, play a card, "
                "place a colored chip on one of the two matching board squares, and draw a replacement card. "
                "Two-eyed Jacks are wild (place a chip anywhere), while one-eyed Jacks remove an opponent's chip. "
                "First player or team to make two (or one in 3-player) lines of 5 chips wins."
            ),
            "number_of_players": "2 to 12 players (individuals or 2–3 teams)",
            "components": [
                "10x10 board printed with playing card faces and 4 wild corners",
                "Two 52-card decks",
                "Blue, green, and red plastic chips",
            ],
            "game_mechanics": [
                "Hand management",
                "Five-in-a-row pattern building",
                "Area control and blocking",
            ],
            "special_features": (
                "Two-eyed Jacks act as wild spaces and one-eyed Jacks remove enemy chips; "
                "corner spaces count for everyone to help complete a 5-chip line."
            ),
            "keywords": [
                "sequence", "five in a row", "one-eyed jack", "two-eyed jack",
                "chips", "playing cards on board", "wild corners",
            ],
            "distinctive_clues": [
                "The board itself is a grid of playing card faces where you place colored poker-like chips",
                "Two-eyed Jacks are wild and let you put a chip anywhere, while one-eyed Jacks remove an opponent's chip",
                "Four corner spaces are wild and count toward making a line of five chips",
            ],
        },
        {
            "game_name": "Connect 4",
            "alternative_names": ["Four in a Row", "Captain's Mistress"],
            "description": (
                "A vertical two-player strategy game where players take turns dropping colored discs "
                "into a standing slotted grid to connect four in a row."
            ),
            "gameplay_and_rules": (
                "Players choose red or yellow discs and drop one disc per turn into any of the 7 vertical "
                "columns of a 6-row upright frame. Discs fall to the lowest unoccupied slot due to gravity. "
                "The first player to align four of their own discs horizontally, vertically, or diagonally wins."
            ),
            "number_of_players": "2 players",
            "components": [
                "Vertical blue 7x6 slotted plastic grid with release lever",
                "21 red discs and 21 yellow discs",
            ],
            "game_mechanics": [
                "Vertical gravity drop",
                "Pattern connection (4 in a row)",
                "Blocking and dual-threat traps",
            ],
            "special_features": (
                "Upright standing board where gravity locks pieces from the bottom up; "
                "bottom slider bar releases all discs noisily when resetting."
            ),
            "keywords": [
                "connect 4", "four in a row", "drop discs", "vertical grid",
                "red and yellow", "gravity", "7x6",
            ],
            "distinctive_clues": [
                "You drop flat red or yellow discs from the top into a standing blue slotted grid",
                "Pieces stack upward from the bottom, and you win by lining up four horizontally, vertically, or diagonally",
                "Pulling a bar at the bottom dumps all the discs out to reset",
            ],
        },
        {
            "game_name": "Checkers",
            "alternative_names": ["Draughts", "American Checkers", "Dama"],
            "description": (
                "A classic two-player diagonal capture board game played on the dark squares of an "
                "8x8 checkerboard using uniform flat round discs."
            ),
            "gameplay_and_rules": (
                "Each player starts with 12 round discs placed on the dark squares of their first three rows. "
                "Normal pieces move diagonally forward one square and capture enemy pieces by jumping diagonally "
                "over them to an empty square beyond (multiple chain jumps are mandatory if available). "
                "Reaching the opponent's back row 'kings' the piece by stacking a second disc on top, "
                "allowing it to move and jump diagonally backward as well."
            ),
            "number_of_players": "2 players",
            "components": [
                "8x8 checkered board",
                "24 flat round discs (12 red/black or light/dark per player)",
            ],
            "game_mechanics": [
                "Diagonal grid movement",
                "Mandatory jumping capture",
                "Piece crowning (kinging)",
            ],
            "special_features": (
                "Only half the squares (the dark ones) are ever used; crowning a king by stacking two discs "
                "together; multi-jump chains in a single turn."
            ),
            "keywords": [
                "checkers", "draughts", "diagonal jump", "king me", "stack disc",
                "8x8 board", "mandatory capture",
            ],
            "distinctive_clues": [
                "Flat round pieces only move diagonally on dark squares and jump over opponent pieces to capture them",
                "When a piece reaches the far edge, another disc is stacked on top to make it a King",
                "Multiple captures in one turn let you hop over several pieces in a zig-zag",
            ],
        },
        {
            "game_name": "Teen Patti",
            "alternative_names": ["3 Patti", "Indian Flush", "Flash"],
            "description": (
                "India's hugely popular three-card gambling and bluffing card game played heavily "
                "during Diwali and social gatherings, inspired by three-card brag and poker."
            ),
            "gameplay_and_rules": (
                "Each player contributes an ante (boot) to the pot and is dealt 3 face-down cards. "
                "Players bet around the table either 'Blind' (without looking at their cards, paying half "
                "the seen stake) or 'Seen' (after viewing their cards). Players can call a 'Sideshow' "
                "with the previous seen player or play to a final 'Show' when two remain. Hand rankings "
                "from highest to lowest: Trail/Trio (three of a kind), Pure Sequence, Sequence, Color (flush), "
                "Pair, and High Card."
            ),
            "number_of_players": "3 to 6 players (up to 10)",
            "components": [
                "Standard 52-card deck",
                "Chips or counters for pot betting",
            ],
            "game_mechanics": [
                "Blind vs Seen betting",
                "Bluffing",
                "Three-card hand ranking",
                "Sideshow comparison",
            ],
            "special_features": (
                "Playing 'blind' at half stake creates intense psychological bluffing; "
                "popular Diwali variations like Muflis (lowest hand wins) and Joker/AK47."
            ),
            "keywords": [
                "teen patti", "three cards", "blind", "seen", "trail", "trio",
                "sideshow", "diwali card game", "flush", "boot",
            ],
            "distinctive_clues": [
                "Every player gets just 3 cards and can bet either 'blind' without looking or 'seen'",
                "A Trail (three of a kind like three Aces) is the highest hand, above Pure Sequence and Color",
                "A famous Indian Diwali card game featuring boot amount, sideshow, and show",
            ],
        },
        {
            "game_name": "Court Piece",
            "alternative_names": ["Rung", "Rang", "Coat Piece", "Hokm"],
            "description": (
                "A widely played four-player partnership trick-taking card game across India and South Asia "
                "where teams compete to win consecutive tricks or a majority of 13 tricks."
            ),
            "gameplay_and_rules": (
                "Players sit in two opposite partnerships using a 52-card deck. Five cards are dealt first; "
                "the trump selector inspects their 5 cards and names the trump suit ('Rung' or 'Hokm'), "
                "after which the remaining 8 cards are dealt (13 each). Players must follow the led suit "
                "if able, or play any card including trump. In Double Sar / Hidden Rung variants, winning "
                "7 tricks wins the hand, or winning two consecutive tricks captures the accumulated pile."
            ),
            "number_of_players": "4 players (2 partnerships of 2)",
            "components": [
                "Standard 52-card deck",
            ],
            "game_mechanics": [
                "Partnership trick-taking",
                "Trump suit selection on first 5 cards",
                "Following suit",
            ],
            "special_features": (
                "Trump suit is chosen after seeing only the first 5 cards before the rest of the 13 are dealt; "
                "giving a 'Court' (winning all 7+ tricks or sweeping) is a prized victory."
            ),
            "keywords": [
                "court piece", "rung", "rang", "hokm", "5 cards trump",
                "trick taking", "partnership", "coat",
            ],
            "distinctive_clues": [
                "Four players in two pairs get 5 cards first so one player can declare the trump suit (Rung)",
                "After trump is declared, the remaining 8 cards are dealt so everyone holds 13 cards",
                "Known across North India and Pakistan as Rung, Rang, or Coat Piece",
            ],
        },
        {
            "game_name": "Bluff",
            "alternative_names": ["Cheat", "I Doubt It", "BS"],
            "description": (
                "A lively deception card game where players lay cards face down while announcing their rank, "
                "and opponents can call 'Bluff!' if they suspect a lie."
            ),
            "gameplay_and_rules": (
                "The entire 52-card deck is dealt equally. Players take turns placing one or more cards "
                "face down in the center pile and declaring a rank (e.g., 'Three Kings'). Either the player "
                "is telling the truth or lying. Any other player may challenge by shouting 'Bluff!'. "
                "If the cards don't match the claim, the liar picks up the entire center pile; if truthful, "
                "the challenger must take the pile. First player to empty their hand wins."
            ),
            "number_of_players": "3 to 10 players",
            "components": [
                "Standard 52-card deck (or two decks for large groups)",
            ],
            "game_mechanics": [
                "Bluffing and deception",
                "Face-down card shedding",
                "Challenge penalty",
            ],
            "special_features": (
                "Reading poker faces and catching lies; massive center piles changing hands on one bad call."
            ),
            "keywords": [
                "bluff", "cheat", "lie", "face down cards", "call bluff",
                "pick up pile", "deception", "party card game",
            ],
            "distinctive_clues": [
                "You place cards face down in the middle and announce what rank they are, even if you are lying",
                "Anyone can challenge you by shouting 'Bluff!' and flipping the cards you just played",
                "Whoever loses the challenge must pick up the entire discard pile into their hand",
            ],
        },
        {
            "game_name": "Mendicot",
            "alternative_names": ["Dehla Pakad", "Mindi", "Mindi Kot"],
            "description": (
                "A beloved Indian four-player partnership trick-taking card game focused specifically on "
                "capturing the four 10s ('Dehlas' or 'Mindis') rather than just counting tricks."
            ),
            "gameplay_and_rules": (
                "Four players form two opposite partnerships with 13 cards each. A trump suit ('Hukam') "
                "is determined either by cutting a card or secretly placing a hidden card from the trump "
                "selector's hand. Players play tricks following suit; whenever a player cannot follow suit, "
                "the hidden trump card is revealed. The team that captures 3 or all 4 of the 10-rank cards "
                "wins; capturing all four 10s scores a 'Mendicot' (or Whitewash if all 13 tricks are won)."
            ),
            "number_of_players": "4 players (2 teams of 2)",
            "components": [
                "Standard 52-card deck",
            ],
            "game_mechanics": [
                "Partnership trick-taking",
                "Hidden trump reveal",
                "Card-point capture (four 10s)",
            ],
            "special_features": (
                "Goal revolves around catching the four 10s (Dehla Pakad literally means 'catch the tens'); "
                "secret face-down trump card revealed only when someone runs out of a suit."
            ),
            "keywords": [
                "mendicot", "dehla pakad", "mindi", "catch the tens",
                "hidden trump", "four tens", "partnership cards",
            ],
            "distinctive_clues": [
                "Two teams of two compete mainly to capture the four 10 cards ('Dehlas' or 'Mindis')",
                "The trump suit is often kept secret in a face-down card until a player cannot follow suit",
                "Winning all four 10s is called a Mendicot",
            ],
        },
        {
            "game_name": "Call Break",
            "alternative_names": ["Lakdi", "Call Bridge", "Ghochi"],
            "description": (
                "A strategic four-player individual trick-taking card game hugely popular in India and Nepal, "
                "where spades are permanently trump and players bid the exact tricks they expect to win."
            ),
            "gameplay_and_rules": (
                "Each of the 4 players receives 13 cards. Before playing, players bid ('call') between 1 "
                "and 8 tricks they promise to win. Spades are always the permanent trump suit. Players must "
                "follow suit and must play a higher card than the current winning card if possible. "
                "Meeting your call scores points equal to your bid (plus 0.1 per extra trick); failing to "
                "reach your bid deducts the bid amount. Played over 5 rounds."
            ),
            "number_of_players": "4 players (individual)",
            "components": [
                "Standard 52-card deck",
                "Scorepad for 5 rounds",
            ],
            "game_mechanics": [
                "Trick bidding (exact contract)",
                "Permanent spade trump",
                "Must-head-the-trick rule",
            ],
            "special_features": (
                "Unlike Spades, Call Break is played solo (no partners) and forces players to beat the "
                "highest card on the table whenever they hold one; 0.1 decimal points for overtricks."
            ),
            "keywords": [
                "call break", "lakdi", "spades trump", "bid tricks",
                "5 rounds", "decimal points", "trick taking",
            ],
            "distinctive_clues": [
                "Four solo players each bid how many tricks they will win out of 13 cards, with Spades always trump",
                "You are forced to play a higher card to beat the table if you hold one in that suit",
                "Extra tricks beyond your bid only score 0.1 points each over five rounds",
            ],
        },
        {
            "game_name": "Bhabhi",
            "alternative_names": ["Bhabho", "Get Away", "Thulla"],
            "description": (
                "A fast, hilarious shedding card game famous across North India and Punjab where "
                "players try to get rid of all their cards so they aren't left holding the last card as the 'Bhabhi'."
            ),
            "gameplay_and_rules": (
                "All 52 cards are dealt among players. Whoever holds the Ace of Spades starts by playing it. "
                "Each round, players must follow the led suit; the highest card of that suit leads the next round. "
                "If a player does not have the led suit, they play any card ('Thulla'), immediately ending the "
                "trick and forcing the player who played the highest card of the led suit to pick up ALL cards "
                "played in that trick. The last player remaining with cards is declared the 'Bhabhi' (loser)."
            ),
            "number_of_players": "3 to 8 players",
            "components": [
                "Standard 52-card deck",
            ],
            "game_mechanics": [
                "Card shedding",
                "Reverse trick avoidance",
                "Thulla interception penalty",
            ],
            "special_features": (
                "Played to avoid being the last loser rather than crowning one winner; "
                "dropping an off-suit 'Thulla' dumps the pile on whoever played the highest card."
            ),
            "keywords": [
                "bhabhi", "thulla", "get away", "ace of spades start",
                "avoid last", "pick up trick", "off-suit",
            ],
            "distinctive_clues": [
                "Whoever holds the Ace of Spades starts, and everyone tries to empty their hand so they aren't the last loser",
                "If someone runs out of the led suit, they play an off-suit 'Thulla' that forces the highest card player to pick up the trick",
                "The final player still holding cards loses and gets nicknamed 'Bhabhi'",
            ],
        },
        {
            "game_name": "Satte Pe Satta",
            "alternative_names": ["7 on 7", "Sevens", "Badam Satti", "Dominoes Card Game"],
            "description": (
                "A classic Indian family card-laying game built around playing 7s first and building "
                "ascending and descending suit sequences up to King and down to Ace."
            ),
            "gameplay_and_rules": (
                "The entire 52-card deck is dealt evenly. Whoever holds the 7 of Hearts ('Badam Satti') "
                "plays it first to the center. On each turn, a player must either place another 7 to open "
                "a new suit row, or extend an open suit upward (8, 9, 10, J, Q, K) or downward (6, 5, 4, 3, 2, A). "
                "If unable to play, the player passes. The first person to play all their cards wins."
            ),
            "number_of_players": "3 to 8 players",
            "components": [
                "Standard 52-card deck",
            ],
            "game_mechanics": [
                "Sequential layout",
                "Hand shedding",
                "Suit blocking",
            ],
            "special_features": (
                "Holding back key 6s or 8s to trap opponents into passing while emptying your own suits; "
                "always starts with the 7 of Hearts."
            ),
            "keywords": [
                "satte pe satta", "sevens", "7 on 7", "badam satti",
                "7 of hearts", "build up to king", "build down to ace",
            ],
            "distinctive_clues": [
                "The player holding the 7 of Hearts places it on the table to start the game",
                "Players build each suit outward from 7 up to King and down to Ace",
                "You can strategically hold back a 6 or 8 to block other players from playing their cards",
            ],
        },
        {
            "game_name": "29 Card Game",
            "alternative_names": ["Twenty-Nine", "28 Card Game (variant)"],
            "description": (
                "A deeply strategic four-player partnership trick-taking game wildly popular in East "
                "and South India using only 32 cards (7 through Ace) where Jacks and 9s are the strongest cards."
            ),
            "gameplay_and_rules": (
                "Uses a stripped 32-card deck (7, 8, 9, 10, J, Q, K, A of each suit). Card rank and point "
                "values are unconventional: Jack = 3 pts (highest), 9 = 2 pts, Ace = 1 pt, 10 = 1 pt, "
                "while K, Q, 8, 7 = 0 pts (total 28 pts + 1 for last trick = 29). Players bid from 16 to 29; "
                "the highest bidder secretly places a trump card face down. Winning tricks with Jacks and 9s "
                "scores points toward fulfilling the contract."
            ),
            "number_of_players": "4 players (2 partnerships of 2)",
            "components": [
                "32-card stripped deck (ranks 7 through Ace)",
            ],
            "game_mechanics": [
                "Partnership bidding",
                "Point-trick taking",
                "Secret trump card",
                "Non-standard card hierarchy (J > 9 > A > 10)",
            ],
            "special_features": (
                "Jack is the strongest card and 9 is the second strongest; Marriage (King + Queen of trump) "
                "gives a 4-point bonus; Seventh-card trump variant."
            ),
            "keywords": [
                "29", "twenty nine", "jack highest", "nine second highest",
                "32 cards", "marriage", "bidding", "secret trump",
            ],
            "distinctive_clues": [
                "Only 32 cards from 7 to Ace are used, and the Jack (3 points) and 9 (2 points) outrank the Ace",
                "Teams bid between 16 and 29 points and hide the trump suit card face down until someone is void",
                "Holding both King and Queen of trump is called a Marriage",
            ],
        },
        {
            "game_name": "Donkey",
            "alternative_names": ["Gadha", "Old Maid (related)", "Spoons / Pig (passing variant)"],
            "description": (
                "A fast-paced Indian children's and family card game where players pass cards simultaneously "
                "or in turns to collect four of a kind and avoid being the last to slap or notice."
            ),
            "gameplay_and_rules": (
                "Use as many four-of-a-kind sets (e.g., all Aces, Kings, Queens, etc.) as there are players. "
                "Deal 4 cards to each player. Everyone simultaneously passes one unwanted card face down to "
                "their neighbor (or in turn) until someone collects four cards of the same rank. That player "
                "quietly places their hand or fingers on the table (or discards); everyone else must notice and "
                "slam their hand down too. The slowest player gets a letter from 'D-O-N-K-E-Y'."
            ),
            "number_of_players": "3 to 13 players",
            "components": [
                "Subset of a standard 52-card deck (4 cards per player)",
            ],
            "game_mechanics": [
                "Simultaneous card passing",
                "Set collection (4 of a kind)",
                "Speed observation and reaction",
            ],
            "special_features": (
                "Quiet hand-slap or nose-touch signal that turns chaotic once one player notices; "
                "elimination spelling out D-O-N-K-E-Y letter by letter."
            ),
            "keywords": [
                "donkey", "gadha", "four of a kind", "pass one card",
                "slowest loses", "spell donkey", "kids card game",
            ],
            "distinctive_clues": [
                "Every player holds 4 cards and passes one to their neighbor trying to collect four of the same rank",
                "Once a player gets four matching cards, everyone races to put their hand down or touch their nose",
                "The slowest player earns a letter until they spell out the animal name",
            ],
        },
        {
            "game_name": "Solitaire",
            "alternative_names": ["Klondike", "Patience"],
            "description": (
                "The classic single-player card game of sorting a shuffled 52-card deck into four "
                "ascending suit foundation piles from Ace to King."
            ),
            "gameplay_and_rules": (
                "Seven tableau columns are dealt from 1 to 7 cards with only the top card face up. "
                "Players move cards between columns in descending rank and alternating red/black colors, "
                "turning over hidden cards beneath. Aces move up to four foundation piles built by suit up "
                "to King. Remaining cards sit in the stock pile, drawn 1 or 3 at a time."
            ),
            "number_of_players": "1 player",
            "components": [
                "Standard 52-card deck",
            ],
            "game_mechanics": [
                "Single-player puzzle",
                "Alternating color descending stacks",
                "Ascending suit foundations",
            ],
            "special_features": (
                "Only Kings can fill empty tableau columns; famous worldwide from classic Windows PC editions."
            ),
            "keywords": [
                "solitaire", "klondike", "single player", "seven columns",
                "alternating red black", "ace to king", "patience",
            ],
            "distinctive_clues": [
                "A solo card game with 7 stepped columns where only the top card is face up",
                "You stack red and black cards alternately in descending order while building Aces up to Kings at the top",
                "Only a King can be moved into an empty column space",
            ],
        },
        {
            "game_name": "Poker",
            "alternative_names": ["Texas Hold'em", "Omaha"],
            "description": (
                "The world's premier card betting game combining hidden hole cards, shared community "
                "cards, probability, and psychological bluffing across betting rounds."
            ),
            "gameplay_and_rules": (
                "In Texas Hold'em, two players post small and big blinds, and everyone receives 2 private "
                "hole cards. Five community cards are revealed in stages: the Flop (3 cards), Turn (1 card), "
                "and River (1 card), with betting rounds (check, bet, call, raise, fold) between each. "
                "Players make the best 5-card hand from Royal Flush down to High Card."
            ),
            "number_of_players": "2 to 10 players",
            "components": [
                "Standard 52-card deck",
                "Poker chips and Dealer button",
            ],
            "game_mechanics": [
                "Shared community cards",
                "Escalating betting rounds",
                "Bluffing and pot odds",
                "5-card hand ranking",
            ],
            "special_features": (
                "Going 'All-In' with chips; Royal Flush as unbeatable top hand; Flop, Turn, and River stages."
            ),
            "keywords": [
                "poker", "texas holdem", "flop", "turn", "river", "all in",
                "blinds", "royal flush", "full house", "chips",
            ],
            "distinctive_clues": [
                "Players get two private cards and combine them with five shared face-up cards in the middle",
                "Betting rounds happen before the Flop, Turn, and River using chips and a dealer button",
                "Hands rank from High Card and Pair up to Full House, Straight Flush, and Royal Flush",
            ],
        },
        {
            "game_name": "Hearts",
            "alternative_names": ["Black Lady", "Chase the Lady"],
            "description": (
                "A four-player trick-taking card game of avoidance where taking Hearts or the dreaded "
                "Queen of Spades scores penalty points—unless you 'Shoot the Moon'."
            ),
            "gameplay_and_rules": (
                "Each player gets 13 cards and passes 3 cards to a neighbor before play begins. "
                "The 2 of Clubs leads first. Players must follow suit. Hearts cannot be led until "
                "someone discards a Heart ('breaking hearts'). Every Heart taken costs 1 point and the "
                "Queen of Spades costs 13 points. Lowest score wins—except capturing all 26 penalty points "
                "gives everyone else 26 points ('Shooting the Moon')."
            ),
            "number_of_players": "4 players",
            "components": [
                "Standard 52-card deck",
                "Scorepad",
            ],
            "game_mechanics": [
                "Trick avoidance (penalty scoring)",
                "Pre-round card passing",
                "All-or-nothing reversal (Shoot the Moon)",
            ],
            "special_features": (
                "Queen of Spades worth 13 penalty points; passing 3 unwanted cards left, right, or across; "
                "Shooting the Moon turns disaster into total victory."
            ),
            "keywords": [
                "hearts", "queen of spades", "13 points", "shoot the moon",
                "avoid points", "pass three cards", "2 of clubs",
            ],
            "distinctive_clues": [
                "You actually want the lowest score by avoiding taking any Heart cards or the Queen of Spades",
                "Before each hand, players pass three cards left, right, or across, and whoever holds the 2 of Clubs leads",
                "If one player takes every single Heart and the Queen of Spades, they 'Shoot the Moon' and penalize everyone else",
            ],
        },
        {
            "game_name": "Bridge",
            "alternative_names": ["Contract Bridge"],
            "description": (
                "A prestigious four-player partnership trick-taking game consisting of a coded bidding "
                "auction followed by declarer play with an exposed 'dummy' hand."
            ),
            "gameplay_and_rules": (
                "Two opposite partnerships receive 13 cards each. In the auction phase, players bid "
                "a contract (level 1–7, representing 7 to 13 tricks, in a suit or No Trump). The winning "
                "bidder becomes Declarer while their partner places all 13 cards face up on the table as "
                "the 'Dummy', controlled by Declarer. Defenders try to defeat the contract."
            ),
            "number_of_players": "4 players (2 partnerships)",
            "components": [
                "Standard 52-card deck",
                "Bidding boxes and score sheet (optional)",
            ],
            "game_mechanics": [
                "Partnership auction bidding",
                "Dummy exposed hand",
                "Contract fulfillment",
            ],
            "special_features": (
                "One partner lays their entire 13-card hand face up as the Dummy; No Trump contracts; "
                "recognized mind sport played competitively in India and worldwide."
            ),
            "keywords": [
                "bridge", "contract bridge", "dummy hand", "no trump",
                "declarer", "grand slam", "auction", "partnership",
            ],
            "distinctive_clues": [
                "After a competitive bidding auction, the winning bidder's partner lays all 13 cards face up as the 'Dummy'",
                "Bids range from 1 to 7 in a suit or 'No Trump', where 7 means winning all 13 tricks (Grand Slam)",
                "The Declarer plays both their own hand and their partner's exposed hand against two defenders",
            ],
        },
        {
            "game_name": "Pachisi",
            "alternative_names": ["Chaupar", "Chausar", "Indian Cross and Circle"],
            "description": (
                "India's ancient royal cross-shaped board game—the ancestor of Ludo—played with "
                "cowrie shells instead of cubical dice on an embroidered cloth board."
            ),
            "gameplay_and_rules": (
                "Four players (often in two opposite partnerships) race four beehive-shaped pieces each "
                "around a four-armed cloth cross board toward the central square ('Charkoni'). Instead of a "
                "6-sided die, players toss 6 or 7 cowrie shells and move according to how many land mouth-up. "
                "Throwing 25 ('Pachis') or 10 ('Das') grants huge leaps and bonus throws. Safe squares "
                "marked with X ('Castle' / Chira) protect pieces from capture."
            ),
            "number_of_players": "2 to 4 players (best as 4 in 2 teams)",
            "components": [
                "Cloth cross-shaped board with 3-column arms and central Charkoni",
                "16 wooden beehive-shaped pawns",
                "6 or 7 cowrie shells (kaudi)",
            ],
            "game_mechanics": [
                "Cowrie-shell randomizer",
                "Cross-and-circle race",
                "Partnership capture",
            ],
            "special_features": (
                "Uses tossed cowrie shells instead of dice; depicted in Indian history (Emperor Akbar "
                "famously played life-sized Pachisi at Fatehpur Sikri); predecessor to modern Ludo."
            ),
            "keywords": [
                "pachisi", "chaupar", "chausar", "cowrie shells", "cloth cross board",
                "ancient indian ludo", "akbar", "beehive pawns",
            ],
            "distinctive_clues": [
                "An ancient Indian cross-shaped cloth board game that uses tossed cowrie shells instead of dice",
                "Named after the high score of 25 ('Pachis') thrown on cowrie shells",
                "Direct historical ancestor of Ludo, often played in two opposite teams",
            ],
        },
        {
            "game_name": "Pallanguzhi",
            "alternative_names": ["Mancala", "Ali Guli Mane", "Vamana Guntalu", "Kuzhipara"],
            "description": (
                "A traditional South Indian seed-sowing Mancala board game played on a hinged wooden "
                "board with two rows of seven hemispherical pits filled with cowrie shells or seeds."
            ),
            "gameplay_and_rules": (
                "Each player controls a row of 7 pits, each starting with 5 or 6 shells/tamarind seeds. "
                "On a turn, a player scoops up all seeds from one of their pits and sows them one by one "
                "counter-clockwise into subsequent pits. When the last seed drops into a pit, they scoop "
                "the next pit's contents and keep sowing (relay sowing) until landing before an empty pit, "
                "capturing all seeds in the pit right past the empty one!"
            ),
            "number_of_players": "2 players",
            "components": [
                "Wooden hinged board with 14 pits (2 rows of 7)",
                "70 to 146 cowrie shells, pebbles, or tamarind/manjadi seeds",
            ],
            "game_mechanics": [
                "Count and capture (Mancala)",
                "Relay seed sowing",
                "Pit accumulation",
            ],
            "special_features": (
                "Played with cowrie shells, tamarind seeds, or red manjadi seeds; builds arithmetic "
                "counting skills; pits holding exactly 4 seeds ('pasu' / cow) are captured mid-turn."
            ),
            "keywords": [
                "pallanguzhi", "mancala", "ali guli mane", "wooden pits",
                "tamarind seeds", "cowrie shells", "sowing", "south indian",
            ],
            "distinctive_clues": [
                "Two players sit across a wooden board carved with two rows of 7 small cup-shaped holes",
                "You scoop up tamarind seeds or cowrie shells and drop them one by one into adjacent pits",
                "Landing before an empty hole lets you capture all the seeds sitting in the pit beyond it",
            ],
        },
        {
            "game_name": "Chowka Bara",
            "alternative_names": ["Ashta Chamma", "Dayakattam", "Pachipeta", "Katte Mane"],
            "description": (
                "A traditional Indian spiral-race board game played on a 5x5 or 7x7 grid using four "
                "cowrie shells or long four-sided sticks where tokens spiral inward to the center."
            ),
            "gameplay_and_rules": (
                "Played on a 5x5 grid with four crossed safe squares along the middle edges. Players toss "
                "four cowrie shells (getting 1, 2, 3, 4, or 8 for 'Ashta') and move their four tokens "
                "counter-clockwise around the outer border before turning inward into the inner ring toward "
                "the center home square. A player must capture at least one opponent token before their "
                "pieces are permitted to enter the inner spiral!"
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "5x5 or 7x7 square grid board with X-marked safe cells",
                "16 tokens (4 per player)",
                "4 cowrie shells or 2 square brass/wooden long dice (Dayam)",
            ],
            "game_mechanics": [
                "Spiral inward track",
                "Cowrie or long-dice throw",
                "Capture-gate requirement",
            ],
            "special_features": (
                "Mandatory 'cut/capture' rule: you cannot enter the inner ring until you have knocked out "
                "at least one opponent's piece; popular across Karnataka, Tamil Nadu, Andhra, and Telangana."
            ),
            "keywords": [
                "chowka bara", "ashta chamma", "dayakattam", "5x5 grid",
                "cowrie shells", "spiral board", "must cut opponent",
            ],
            "distinctive_clues": [
                "Played on a 5x5 square grid where crossed safe squares sit in the middle of each outer side",
                "Tokens travel around the outer loop and must capture an opponent's piece before spiraling inward",
                "Uses four tossed cowrie shells (scoring 1, 2, 3, 4, or 8) or rectangular spinning sticks",
            ],
        },
        {
            "game_name": "Bagh-Chal",
            "alternative_names": ["Aadu Puli Aattam", "Tiger and Goats", "Puli Joodam"],
            "description": (
                "An asymmetric Himalayan and South Indian strategy board game pitting a few powerful "
                "predator Tigers against a large herd of Goats trying to trap them."
            ),
            "gameplay_and_rules": (
                "In Bagh-Chal (4 tigers vs 20 goats on a 5x5 diagonal grid) and Aadu Puli Aattam "
                "(3 tigers vs 15 goats on a triangular/mountain grid), goats are placed on intersections "
                "one by one while tigers move along lines and capture goats by jumping over them onto an "
                "empty adjacent intersection (like checkers). Once all goats are placed, goats also move "
                "along lines. Tigers win by capturing 5 goats; goats win by blocking all tigers from moving."
            ),
            "number_of_players": "2 players",
            "components": [
                "5x5 grid with diagonal lines (Bagh-Chal) or triangular pinnacle grid (Aadu Puli Aattam)",
                "3 or 4 Tiger pieces",
                "15 or 20 Goat pieces",
            ],
            "game_mechanics": [
                "Asymmetric sides",
                "Jump capture vs encirclement",
                "Drop-then-move placement phase",
            ],
            "special_features": (
                "Completely different objectives for each side: Tigers hunt and jump to eat goats, "
                "while Goats never capture and only win by surrounding all tigers."
            ),
            "keywords": [
                "bagh chal", "aadu puli aattam", "tiger and goats", "puli joodam",
                "asymmetric", "jump capture", "surround tigers",
            ],
            "distinctive_clues": [
                "One player controls 3 or 4 Tigers while the other controls 15 or 20 Goats",
                "Tigers eat Goats by jumping over them along grid lines to an empty spot beyond",
                "Goats cannot capture Tigers—they win by boxing all the Tigers in so none can move",
            ],
        },
        {
            "game_name": "Navakankari",
            "alternative_names": ["Nine Men's Morris", "Char Bhar", "Daadi", "Navagraha"],
            "description": (
                "An ancient alignment strategy game widely drawn on Indian floors and boards featuring "
                "three concentric squares where players form lines of three ('mills') to remove opponent pieces."
            ),
            "gameplay_and_rules": (
                "The board consists of three nested concentric squares connected at the midpoints of their "
                "sides (24 intersections total). Each player has 9 pieces. Phase 1: Players alternate "
                "placing pieces on empty intersections. Forming three in a row ('mill' / 'char') lets you "
                "remove one opponent piece. Phase 2: Slide pieces along lines to adjacent points to keep "
                "forming mills. Phase 3: When down to 3 pieces, a player can 'fly' to any empty intersection."
            ),
            "number_of_players": "2 players",
            "components": [
                "Board with 3 concentric squares connected at midpoints (24 points)",
                "18 pieces (9 per player, e.g., stones, shells, or discs)",
            ],
            "game_mechanics": [
                "Three-in-a-row mill alignment",
                "Piece placement then sliding",
                "Flying endgame mechanic",
            ],
            "special_features": (
                "Three concentric nested squares; opening and closing the same mill back and forth; "
                "commonly known as Char Bhar or Daadi in India."
            ),
            "keywords": [
                "navakankari", "nine mens morris", "char bhar", "daadi",
                "concentric squares", "mill", "three in a row", "9 pieces",
            ],
            "distinctive_clues": [
                "Played on three nested concentric squares connected by lines at the middle of each edge",
                "Each player has 9 pieces and tries to line up 3 in a row to remove an opponent's piece",
                "When reduced to only 3 pieces, your pieces gain the ability to jump anywhere on the board",
            ],
        },
        {
            "game_name": "Sholo Guti",
            "alternative_names": ["Sixteen Soldiers", "Bara Tehni", "16 Guti"],
            "description": (
                "A traditional rural Indian and Bangladeshi capture board game played on a diamond-and-grid "
                "pattern with 16 pieces per side jumping over each other."
            ),
            "gameplay_and_rules": (
                "Played on a 5x5 intersecting grid flanked by two triangular end-zones (37 points total). "
                "Each player starts with 16 beads or pebbles ('guti') filling their half, leaving only "
                "the dead center intersection empty. Players move one step along any line or jump over "
                "an adjacent enemy piece onto an empty space beyond to capture it. First to eliminate all "
                "16 opponent pieces wins."
            ),
            "number_of_players": "2 players",
            "components": [
                "37-point grid board with two triangular extensions",
                "32 beads or pebbles (16 per player)",
            ],
            "game_mechanics": [
                "Checkers-like leap capture",
                "Line-following movement",
                "Total piece elimination",
            ],
            "special_features": (
                "Starts with 32 pieces crowded on 37 spots with only the center dot empty; "
                "frequently sketched with chalk on floors across Bengal, Assam, and North India."
            ),
            "keywords": [
                "sholo guti", "16 guti", "sixteen soldiers", "bara tehni",
                "center empty", "pebbles", "jump capture",
            ],
            "distinctive_clues": [
                "Each player starts with 16 beads or pebbles facing across a grid with triangles at both ends",
                "Only the single center intersection starts empty at the beginning of the match",
                "You capture enemy beads by jumping straight over them along the drawn lines",
            ],
        },
        {
            "game_name": "Tic-Tac-Toe",
            "alternative_names": ["Zero Kata", "Noughts and Crosses", "Xs and Os"],
            "description": (
                "The simplest paper-and-pencil or tabletop 3x3 alignment game where two players "
                "alternate placing X and O marks to get three in a row."
            ),
            "gameplay_and_rules": (
                "Played on a 3x3 grid of 9 squares. One player uses X and the other uses O (Zero). "
                "Players take turns marking an empty square. The first player to place three of their "
                "marks horizontally, vertically, or diagonally wins; if all 9 squares fill with no winner, "
                "it ends in a draw (cat's game)."
            ),
            "number_of_players": "2 players",
            "components": [
                "3x3 grid (drawn on paper or wooden tray)",
                "X and O markers",
            ],
            "game_mechanics": [
                "3x3 grid placement",
                "Three-in-a-row alignment",
            ],
            "special_features": (
                "Called 'Zero Kata' across Indian schools; solved game ending in a draw with optimal play."
            ),
            "keywords": [
                "tic tac toe", "zero kata", "noughts and crosses", "3x3 grid",
                "x and o", "three in a row",
            ],
            "distinctive_clues": [
                "Drawn quickly as two vertical and two horizontal crossing lines forming 9 boxes",
                "One player writes X ('Kata') and the other writes O ('Zero') trying to get three in a row",
                "Usually ends in a draw when both players know how to block",
            ],
        },
        {
            "game_name": "Catan",
            "alternative_names": ["Settlers of Catan"],
            "description": (
                "The modern gateway strategy board game where players build settlements, roads, and "
                "cities on a modular hexagonal island by collecting and trading five resources."
            ),
            "gameplay_and_rules": (
                "A modular island is assembled from hexagonal terrain tiles producing Brick, Lumber, "
                "Wool, Grain, and Ore, each marked with a number token (2–12). On each turn, roll two dice; "
                "all players with settlements bordering tiles matching the sum collect resources. Rolling a 7 "
                "triggers the Robber, forcing players with over 7 cards to discard half and blocking one tile. "
                "Trade resources with opponents and spend them to build roads, settlements, cities, and "
                "Development Cards. First to 10 Victory Points wins."
            ),
            "number_of_players": "3 to 4 players (5 to 6 with expansion)",
            "components": [
                "19 hexagonal terrain tiles and sea frame",
                "Numbered circular tokens (2–12)",
                "Resource cards (Wood, Brick, Sheep, Wheat, Ore) and Development cards",
                "Wooden roads, settlements, cities, Robber pawn, 2 dice",
            ],
            "game_mechanics": [
                "Modular hexagonal map",
                "Dice-triggered resource production",
                "Open player-to-player trading",
                "Network building",
            ],
            "special_features": (
                "Every player can collect resources on every turn regardless of whose roll it is; "
                "Longest Road and Largest Army 2-point bonuses; 'Got wood for sheep?' trading."
            ),
            "keywords": [
                "catan", "settlers", "hexagons", "brick wood sheep wheat ore",
                "robber on 7", "settlements and cities", "longest road", "10 victory points",
            ],
            "distinctive_clues": [
                "The board is made of hexagonal tiles producing wood, brick, sheep, wheat, and ore",
                "Rolling a 7 lets you move the black Robber onto a hex to block its production and steal a card",
                "Players constantly negotiate trades to build roads, settlements, and cities up to 10 points",
            ],
        },
        {
            "game_name": "Ticket to Ride",
            "alternative_names": ["Ticket to Ride Europe", "Ticket to Ride India"],
            "description": (
                "A colorful railway route-building board game where players collect matching train "
                "cards to claim colored tracks across a map and connect secret destination cities."
            ),
            "gameplay_and_rules": (
                "Players draw colored Train Car cards (plus rainbow Locomotives) and secret Destination "
                "Tickets showing two cities to connect. On a turn, a player either draws 2 Train cards, "
                "discards matching colored cards to place plastic train cars on a route of that color and "
                "length, or draws new Destination Tickets. Completed tickets award bonus points at the end, "
                "while uncompleted tickets subtract points."
            ),
            "number_of_players": "2 to 5 players",
            "components": [
                "Map board showing cities connected by colored train routes",
                "Colored plastic train cars (45 per player)",
                "Colored Train Car cards and Destination Ticket cards",
            ],
            "game_mechanics": [
                "Set collection",
                "Route/network building",
                "Secret end-game objectives",
            ],
            "special_features": (
                "Rainbow Locomotive cards serve as wilds; tense race to claim bottleneck routes before "
                "opponents block your cross-country rail connection; has an official India map expansion."
            ),
            "keywords": [
                "ticket to ride", "trains", "railway routes", "destination tickets",
                "colored train cards", "locomotive wild", "connect cities",
            ],
            "distinctive_clues": [
                "You collect sets of matching colored train cards to place tiny plastic train cars between cities on a map",
                "Secret Destination Tickets give bonus points if your rail line connects both cities, or subtract points if unfinished",
                "Rainbow Locomotive cards act as wilds for any color track",
            ],
        },
        {
            "game_name": "Codenames",
            "alternative_names": ["Codenames Pictures (variant)"],
            "description": (
                "A brilliant team word-association party game where a Spymaster gives single-word clues "
                "to help teammates identify secret agent words while avoiding the deadly Assassin."
            ),
            "gameplay_and_rules": (
                "25 word cards are laid out in a 5x5 grid. Players split into Red and Blue teams, each "
                "with one Spymaster who sees a secret 5x5 color key card. On a turn, the Spymaster says "
                "exactly one word and a number (e.g., 'Ocean: 3') linking multiple team words on the grid. "
                "Field operatives touch cards to guess them; touching an enemy card helps the other team, "
                "a bystander ends the turn, and touching the black Assassin card loses the game instantly."
            ),
            "number_of_players": "4 to 8+ players (2 teams)",
            "components": [
                "Double-sided word cards (25 placed in a 5x5 grid)",
                "5x5 key grid card in stand",
                "Red, blue, bystander, and black Assassin tiles",
            ],
            "game_mechanics": [
                "Word association",
                "One-word clue giving",
                "Team deduction",
                "Press-your-luck guessing",
            ],
            "special_features": (
                "Spymasters must keep a stone face and speak only 'Word + Number'; instant-loss Assassin word."
            ),
            "keywords": [
                "codenames", "spymaster", "5x5 word grid", "one word clue",
                "assassin", "red team blue team", "word association",
            ],
            "distinctive_clues": [
                "25 random word cards lie in a 5x5 grid while two Spymasters share a secret color map",
                "A Spymaster can only say one word plus a number to link several words on the table at once",
                "Guessing the black Assassin word causes your entire team to lose on the spot",
            ],
        },
        {
            "game_name": "Clue",
            "alternative_names": ["Cluedo"],
            "description": (
                "The classic murder-mystery deduction board game where players explore a mansion's rooms "
                "to deduce Who committed the crime, with What weapon, and in Which room."
            ),
            "gameplay_and_rules": (
                "At setup, one Suspect card, one Weapon card, and one Room card are secretly placed into a "
                "confidential envelope; remaining cards are dealt to players. Players roll dice to move "
                "colored pawns (Miss Scarlet, Colonel Mustard, etc.) between rooms like the Kitchen, Study, "
                "and Ballroom. Entering a room lets you make a Suggestion ('I suspect Prof. Plum with the "
                "Candlestick in the Library'); neighbors secretly disprove it by showing one matching card. "
                "Once sure, make a final Accusation and check the envelope."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "Mansion floor-plan board with 9 rooms and secret passages",
                "6 suspect pawns and 6 miniature weapons (Candlestick, Rope, Wrench, etc.)",
                "Suspect, Weapon, and Room cards",
                "Confidential case envelope and detective notepad",
            ],
            "game_mechanics": [
                "Process-of-elimination deduction",
                "Hidden solution envelope",
                "Private card refutation",
            ],
            "special_features": (
                "Corner rooms connected by diagonal Secret Passages; iconic suspects like Miss Scarlet "
                "and Colonel Mustard; wrong final accusation eliminates you from winning."
            ),
            "keywords": [
                "clue", "cluedo", "murder mystery", "suspect weapon room",
                "envelope", "miss scarlet", "candlestick", "mansion", "deduction",
            ],
            "distinctive_clues": [
                "Three cards—a suspect, a weapon, and a room—are locked inside a secret envelope at the start",
                "You move around mansion rooms like the Conservatory and Billiard Room checking clues off a notepad",
                "Players whisper suggestions and secretly flash one card to prove you wrong",
            ],
        },
        {
            "game_name": "Scotland Yard",
            "alternative_names": ["Mister X"],
            "description": (
                "A thrilling hidden-movement deduction game where a team of detectives cooperates "
                "to corner an invisible criminal ('Mister X') traveling across London by taxi, bus, and metro."
            ),
            "gameplay_and_rules": (
                "One player plays Mister X secretly recording their location number on a concealed logbook "
                "covered by transport tickets (Taxi, Bus, Underground, or Black Boat ticket). Up to 5 "
                "detectives move visibly on the London map using their own finite tickets. Mister X only "
                "places their pawn on the board briefly at turns 3, 8, 13, 18, and 24. Detectives win by "
                "landing on Mister X's current station; Mister X wins by surviving 24 rounds."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "London city map with numbered transit stations",
                "Mister X travel logbook and paper visor",
                "Taxi, Bus, Underground, Black, and Double-Move tickets",
                "6 colored pawns",
            ],
            "game_mechanics": [
                "One-vs-many cooperative hunt",
                "Hidden movement",
                "Ticket/resource constraint",
            ],
            "special_features": (
                "Mister X wears a visor or writes secret station numbers hidden behind used transit tickets, "
                "surfacing only every 5 turns."
            ),
            "keywords": [
                "scotland yard", "mister x", "london map", "taxi bus underground",
                "hidden movement", "detectives", "catch criminal",
            ],
            "distinctive_clues": [
                "One player is invisible on a London city map, writing secret station numbers in a logbook",
                "The detectives see only which transport ticket (Taxi, Bus, or Underground) the fugitive used",
                "The fugitive's pawn only appears briefly on turns 3, 8, 13, 18, and 24 while detectives close in",
            ],
        },
        {
            "game_name": "Battleship",
            "alternative_names": ["Sea Battle"],
            "description": (
                "A classic two-player hidden-grid guessing game where players secretly arrange a fleet "
                "of warships and call out coordinates to sink the opponent's navy."
            ),
            "gameplay_and_rules": (
                "Each player hides 5 ships (sizes 5, 4, 3, 3, and 2) horizontally or vertically on a "
                "10x10 ocean grid (rows A–J, columns 1–10) behind a hinged privacy screen. Players alternate "
                "calling a coordinate (like 'B-4'). The opponent answers 'Hit!' or 'Miss!', marking shots "
                "with red and white pegs on their vertical target grid. Calling 'You sunk my Battleship!' "
                "happens when every square of a vessel is hit. First to sink all 5 ships wins."
            ),
            "number_of_players": "2 players",
            "components": [
                "2 folding plastic battle cases with lower ocean grid and vertical target grid",
                "10 plastic ships (5 per player)",
                "Red hit pegs and white miss pegs",
            ],
            "game_mechanics": [
                "Hidden grid placement",
                "Coordinate deduction",
                "Process of elimination",
            ],
            "special_features": (
                "Hinged suitcase-style boards keeping fleets hidden; red and white plastic pegs; "
                "classic 'Hit!', 'Miss!', and 'You sunk my Battleship!' callouts."
            ),
            "keywords": [
                "battleship", "hit and miss", "red and white pegs", "coordinates",
                "navy ships", "10x10 grid", "hidden fleet",
            ],
            "distinctive_clues": [
                "Two players sit facing hinged plastic cases hiding five warships on an A–J by 1–10 grid",
                "You call out grid coordinates like 'D-6' and hear back 'Hit!' or 'Miss!'",
                "White pegs track misses and red pegs mark hits on your vertical target board",
            ],
        },
        {
            "game_name": "Risk",
            "alternative_names": ["Risk Global Domination"],
            "description": (
                "The iconic world-conquest war board game where players deploy armies across 42 territories "
                "on six continents and battle with red and white dice."
            ),
            "gameplay_and_rules": (
                "Players divide 42 world territories and reinforce troops at the start of every turn based "
                "on territory count and full-continent bonuses (e.g., Australia +2, Asia +7). During combat, "
                "attackers roll up to 3 red dice against up to 2 white defender dice, comparing highest rolls "
                "in pairs (ties go to the defender). Conquering at least one territory earns a Risk card, "
                "which sets trade in for massive troop reinforcements. Goal: conquer the entire world."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "World map divided into 42 territories across 6 continents",
                "Colored army miniatures (infantry, cavalry, artillery)",
                "Territory cards and 5 dice (3 red, 2 white)",
            ],
            "game_mechanics": [
                "Area control and conquest",
                "Dice-resolved combat",
                "Continent bonus hold",
                "Card set escalation",
            ],
            "special_features": (
                "Famous 'Australia turtle' strategy; massive dice battles; alliances and betrayals "
                "over multi-hour sessions."
            ),
            "keywords": [
                "risk", "world domination", "42 territories", "continents",
                "red and white dice", "armies", "conquer",
            ],
            "distinctive_clues": [
                "You place plastic armies on a world map of 42 territories across six continents",
                "Battles are resolved by comparing up to 3 red attacker dice against up to 2 white defender dice",
                "Controlling an entire continent like Australia or Europe grants extra troops each turn",
            ],
        },
        {
            "game_name": "Othello",
            "alternative_names": ["Reversi"],
            "description": (
                "An abstract strategy board game played on an 8x8 green grid with two-sided black-and-white "
                "discs that flip colors whenever trapped between two opponent discs."
            ),
            "gameplay_and_rules": (
                "Starts with 4 discs placed diagonally in the center (2 black, 2 white). Players take turns "
                "placing a disc of their color so that it outflanks (brackets) one or more opponent discs in "
                "a straight horizontal, vertical, or diagonal line. All bracketed opponent discs flip over "
                "to the active player's color. When the board fills or neither player can move, the player "
                "with more discs showing their color wins."
            ),
            "number_of_players": "2 players",
            "components": [
                "8x8 green grid board",
                "64 reversible discs (black on one side, white on the other)",
            ],
            "game_mechanics": [
                "Tile placement",
                "Sandwich/outflank flipping",
                "Corner control strategy",
            ],
            "special_features": (
                "Tagline 'A minute to learn, a lifetime to master'; dramatic late-game swings where half "
                "the board flips colors at once; corner squares can never be flipped."
            ),
            "keywords": [
                "othello", "reversi", "black and white discs", "flip",
                "sandwich", "8x8 green board", "corners",
            ],
            "distinctive_clues": [
                "Every round piece is black on one side and white on the other on an 8x8 green grid",
                "Trapping a line of opponent pieces between two of yours flips all of them over to your color",
                "Securing the four corners is vital because corner discs can never be flipped",
            ],
        },
        {
            "game_name": "Chinese Checkers",
            "alternative_names": ["Sternhalma"],
            "description": (
                "A multi-player star-shaped marble-hopping race game where players hop their 10 colored "
                "marbles into the opposite corner of a six-pointed star."
            ),
            "gameplay_and_rules": (
                "Played on a hex-grid board shaped like a six-pointed star. Each player places 10 marbles "
                "in one star point and tries to move all 10 into the point directly across. On a turn, "
                "move one marble to an adjacent empty hole OR make a chain of single-marble hops over "
                "adjacent marbles (your own or opponents') without removing any jumped marbles."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "Six-pointed star board with 121 holes",
                "60 colored marbles or pegs (10 each in 6 colors)",
            ],
            "game_mechanics": [
                "Chain hopping without capture",
                "Point-to-point race",
                "Ladder-building across center",
            ],
            "special_features": (
                "Contrary to its name, invented in Germany (Sternhalma) and involves no capturing; "
                "building long 'ladders' of marbles to leap across the entire star in one turn."
            ),
            "keywords": [
                "chinese checkers", "six pointed star", "marbles", "hop over",
                "no capture", "10 marbles", "opposite triangle",
            ],
            "distinctive_clues": [
                "Played on a six-pointed star board filled with colorful marbles or pegs",
                "You race your 10 marbles to the opposite triangle by chaining long hops over other marbles",
                "Unlike regular checkers, jumping over pieces does NOT remove them from the board",
            ],
        },
        {
            "game_name": "Backgammon",
            "alternative_names": ["Nardi", "Tavla", "Trictrac"],
            "description": (
                "One of the oldest two-player race-and-blocking board games where 15 checkers per side "
                "travel in opposite directions across 24 narrow triangles guided by dice."
            ),
            "gameplay_and_rules": (
                "Each player has 15 checkers moving in opposite U-shaped paths around 24 alternating colored "
                "triangles ('points') toward their home quadrant, then 'bearing off' the board. Roll two dice "
                "and move one checker per die (or one checker twice); rolling doubles grants four moves. "
                "A lone checker ('blot') can be hit by an opponent and sent to the center bar, forcing it "
                "to re-enter from the start. Includes a doubling cube (2, 4, 8, 16, 32, 64) for stakes."
            ),
            "number_of_players": "2 players",
            "components": [
                "Folding briefcase board with 24 pointed triangles and central bar",
                "30 checkers (15 light, 15 dark)",
                "4 regular dice, 2 dice cups, and 1 doubling cube",
            ],
            "game_mechanics": [
                "Roll and move",
                "Opposite-direction race",
                "Single-piece hitting (bar)",
                "Doubling cube stakes",
            ],
            "special_features": (
                "Doubling cube numbered 2 to 64; rolling doubles gives 4 moves instead of 2; "
                "single unprotected pieces get knocked onto the middle bar."
            ),
            "keywords": [
                "backgammon", "24 triangles", "15 checkers", "doubling cube",
                "bar", "bearing off", "doubles four moves",
            ],
            "distinctive_clues": [
                "Played inside a folding case with 24 long pointed triangles and 15 round checkers per player",
                "A single unprotected checker gets knocked onto the center bar if an opponent lands on it",
                "Includes a special 6-sided doubling cube labeled 2, 4, 8, 16, 32, and 64",
            ],
        },
        {
            "game_name": "Dominoes",
            "alternative_names": ["Bones", "Double-Six Dominoes", "Mexican Train"],
            "description": (
                "A timeless tile-matching game played with rectangular black-and-white tiles marked with "
                "two halves of dice-like pips, linked end-to-end by matching numbers."
            ),
            "gameplay_and_rules": (
                "A standard Double-Six set has 28 tiles ranging from 0-0 (blank-blank) to 6-6. Players "
                "draw tiles (typically 7 each) and take turns matching one end of a tile in their hand to "
                "an open end on the growing chain. Doubles are placed crosswise. If unable to match, draw "
                "from the remaining 'boneyard' or pass. First to empty their hand (or lowest pip count) wins."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "28 rectangular ivory or black tiles with 0 to 6 pips per half",
            ],
            "game_mechanics": [
                "End-to-end number matching",
                "Hand shedding",
                "Boneyard draw",
            ],
            "special_features": (
                "Tiles with equal halves ('doubles') sit sideways; remaining pile is called the 'boneyard'."
            ),
            "keywords": [
                "dominoes", "pips", "rectangular tiles", "double six",
                "boneyard", "match ends", "chain",
            ],
            "distinctive_clues": [
                "Rectangular tiles divided down the middle with dice-like dots (pips) from blank up to 6",
                "Players build a snaking line by matching identical pip numbers end-to-end, placing doubles sideways",
                "When you have no matching tile, you draw from the 'boneyard'",
            ],
        },
        {
            "game_name": "Rummikub",
            "alternative_names": ["Tile Rummy"],
            "description": (
                "A tile-based version of rummy where players lay down and rearrange numbered tiles on the "
                "table into runs of the same color or groups of the same number."
            ),
            "gameplay_and_rules": (
                "Uses 106 tiles: numbers 1–13 in four colors (twice each) plus 2 smiley-face Joker tiles. "
                "Each player draws 14 tiles onto a rack. To make an initial meld, play sets totaling at least "
                "30 points. Afterward, players can add tiles OR freely split, shift, and rearrange existing "
                "runs and groups already on the table as long as every resulting group on the table remains "
                "a valid set of 3+ tiles. First to empty their rack shouts 'Rummikub!' and wins."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "106 numbered plastic tiles (1–13 in 4 colors + 2 Jokers)",
                "4 tile racks",
            ],
            "game_mechanics": [
                "Set and run building",
                "Table manipulation (rearranging shared melds)",
                "30-point initial meld",
            ],
            "special_features": (
                "Anyone can break apart and recombine sets already played on the table on their turn; "
                "requires a 30-point opening play before manipulating table tiles."
            ),
            "keywords": [
                "rummikub", "numbered tiles", "1 to 13", "four colors",
                "rearrange table", "30 points", "smiley joker",
            ],
            "distinctive_clues": [
                "Played with numbered plastic tiles 1 to 13 in four colors on personal racks, like tile Rummy",
                "Once you play an opening 30 points, you can rearrange and split sets already on the table",
                "Includes two smiley-face Joker tiles that can stand in for any number and color",
            ],
        },
        {
            "game_name": "Pictionary",
            "alternative_names": ["Quick Draw"],
            "description": (
                "A hilarious team party drawing game where one player sketches clues under a sand timer "
                "while teammates race to shout out the secret word or phrase."
            ),
            "gameplay_and_rules": (
                "Teams roll a die to advance around colored squares representing categories (Person/Place/Animal, "
                "Object, Action, Difficult, All Play). A designated 'Picturist' draws a card and has 60 seconds "
                "on a sand timer to sketch the prompt without speaking, gesturing, or writing letters/numbers. "
                "Teammates yell guesses until someone nails the exact phrase; 'All Play' pits all teams at once."
            ),
            "number_of_players": "4 to 16 players (2+ teams)",
            "components": [
                "Game board with category spaces and category die",
                "Prompt cards, drawing pads, pencils, 1-minute sand timer",
            ],
            "game_mechanics": [
                "Timed sketching",
                "Team guessing",
                "No letters or verbal clues restriction",
            ],
            "special_features": (
                "Strict ban on letters, numbers, or speaking while drawing; frantic 'All Play' rounds "
                "where every team sketches the same prompt simultaneously."
            ),
            "keywords": [
                "pictionary", "drawing", "sketch", "sand timer", "guess the word",
                "no letters", "party game", "all play",
            ],
            "distinctive_clues": [
                "One teammate silently sketches a secret phrase on paper while teammates shout guesses before a sand timer runs out",
                "You are strictly forbidden from writing letters, numbers, or speaking while drawing",
                "On 'All Play' spaces, every team's drawer races to get their team to guess the same word first",
            ],
        },
        {
            "game_name": "Taboo",
            "alternative_names": ["Forbidden Words"],
            "description": (
                "A fast-talking team party game where you try to make teammates guess a target word "
                "without uttering any of the five forbidden 'taboo' clue words—or else get buzzed."
            ),
            "gameplay_and_rules": (
                "A clue-giver draws cards and tries to describe the top bold word to their team before "
                "the sand timer expires. However, the card lists 5 closely related 'Taboo' words you cannot "
                "say (nor rhyming hints or 'sounds like'). An opposing watcher looks over your shoulder and "
                "presses a loud squeaker buzzer if you slip up, losing that card's point."
            ),
            "number_of_players": "4 to 10+ players (2 teams)",
            "components": [
                "Double-sided word cards with 5 forbidden words",
                "Squeaker buzzer",
                "Sand timer and card tray",
            ],
            "game_mechanics": [
                "Restricted verbal clue-giving",
                "Real-time opponent policing",
                "Speed round guessing",
            ],
            "special_features": (
                "Iconic squeaker buzzer held by an opponent peeking over your shoulder to catch banned words."
            ),
            "keywords": [
                "taboo", "forbidden words", "buzzer", "squeaker", "guess word",
                "cannot say", "party game", "timer",
            ],
            "distinctive_clues": [
                "You describe a target word to your team, but 5 obvious related words listed on the card are banned",
                "An opponent watches your card over your shoulder ready to mash a squeaker buzzer if you say a forbidden word",
                "You also cannot use gestures, 'sounds like', or abbreviations",
            ],
        },
        {
            "game_name": "Guess Who?",
            "alternative_names": ["Guess Who"],
            "description": (
                "A two-player yes-or-no deduction game where each player tries to identify the opponent's "
                "secret cartoon character by flipping down plastic portrait windows."
            ),
            "gameplay_and_rules": (
                "Each player has a board holding 24 upright hinged tiles showing cartoon faces with varied "
                "traits (glasses, hats, beards, hair color, rosy cheeks) and draws one secret Mystery Card. "
                "Players alternate asking one yes-or-no question ('Does your person wear glasses?'). "
                "Depending on the answer, flip down all eliminated portraits until only one face remains."
            ),
            "number_of_players": "2 players",
            "components": [
                "2 plastic hinged frame boards (red and blue) with 24 portrait tiles each",
                "24 Mystery character cards",
            ],
            "game_mechanics": [
                "Yes/no binary questioning",
                "Visual trait elimination",
                "Flip-down board tracking",
            ],
            "special_features": (
                "Satisfying snapping sound of flipping down plastic portrait tiles; classic trait questions "
                "about hats, mustaches, glasses, and baldness."
            ),
            "keywords": [
                "guess who", "flip down faces", "glasses hat beard", "yes or no",
                "24 characters", "two player kids",
            ],
            "distinctive_clues": [
                "Each player holds a plastic tray with 24 upright cartoon character faces that snap down flat",
                "You take turns asking yes-or-no visual questions like 'Does your person have a hat or glasses?'",
                "Eliminated portraits are flipped down until you deduce your opponent's secret mystery card",
            ],
        },
        {
            "game_name": "Mastermind",
            "alternative_names": ["Codebreaker", "Bulls and Cows (board version)"],
            "description": (
                "A classic two-player logic codebreaking game where a Codebreaker guesses a hidden "
                "sequence of four colored pegs using black and white feedback pins."
            ),
            "gameplay_and_rules": (
                "The Codemaker hides a secret 4-peg color code behind a plastic shield. The Codebreaker "
                "has 10 or 12 rows to guess it by placing 4 colored pegs per row. After each guess, the "
                "Codemaker places small key pegs: a black/red pin for each peg that is the right color in "
                "the right position, and a white pin for a right color in the wrong position (without "
                "revealing which peg is which)."
            ),
            "number_of_players": "2 players",
            "components": [
                "Decoder board with 10–12 rows of 4 large holes + 4 small key holes, and secret shield",
                "Large colored code pegs (6 colors)",
                "Small black and white key feedback pegs",
            ],
            "game_mechanics": [
                "Codebreaking logic deduction",
                "Positional vs color-only feedback",
            ],
            "special_features": (
                "No direct mapping between key pegs and individual slots, requiring pure deductive logic; "
                "inspired by the paper game Bulls and Cows."
            ),
            "keywords": [
                "mastermind", "codebreaker", "colored pegs", "black and white pins",
                "secret 4 color code", "logic deduction",
            ],
            "distinctive_clues": [
                "One player hides a secret sequence of 4 colored pegs behind a small plastic shield",
                "After each row guess, you receive small black pegs (right color, right spot) and white pegs (right color, wrong spot)",
                "You have 10 or 12 rows to crack the hidden color combination",
            ],
        },
        {
            "game_name": "Exploding Kittens",
            "alternative_names": ["Exploding Kittens Party Pack"],
            "description": (
                "A Russian-roulette-inspired comedic card game featuring quirky cat illustrations where "
                "drawing an Exploding Kitten eliminates you unless you hold a Defuse card."
            ),
            "gameplay_and_rules": (
                "Play as many action cards from your hand as you want—Skip, Attack, Shuffle, See the Future, "
                "Favor, or Nope—then end your turn by drawing a card from the deck. If you draw an Exploding "
                "Kitten, you explode and are out unless you play a Defuse card (laser pointer, catnip) and "
                "secretly re-insert the Exploding Kitten anywhere back into the deck. Last player alive wins."
            ),
            "number_of_players": "2 to 5 players",
            "components": [
                "56 illustrated cards including Exploding Kittens, Defuse, Nope, Attack, Skip, See the Future",
            ],
            "game_mechanics": [
                "Push-your-luck deck draw",
                "Player elimination",
                "Action cancellation ('Nope' cards)",
            ],
            "special_features": (
                "Defuse cards let you secretly hide the Exploding Kitten right on top to trap the next player; "
                "hilarious Oatmeal comic artwork; 'Nope' card cancels almost any action instantly."
            ),
            "keywords": [
                "exploding kittens", "defuse", "nope card", "see the future",
                "russian roulette", "last survivor", "cat cards",
            ],
            "distinctive_clues": [
                "Each turn ends by drawing from a deck containing deadly Exploding Kitten cards",
                "If you draw one, you must discard a Defuse card and secretly slip the Exploding Kitten back anywhere in the deck",
                "Includes 'Nope' cards to cancel someone else's action and 'See the Future' to peek at the top three cards",
            ],
        },
        {
            "game_name": "Dixit",
            "alternative_names": ["Dixit Odyssey"],
            "description": (
                "An imaginative storytelling and visual guessing game played with surreal, dreamlike "
                "illustrated cards where clues must be neither too obvious nor too obscure."
            ),
            "gameplay_and_rules": (
                "Players hold 6 large surreal artwork cards. On a turn, the Storyteller secretly chooses "
                "one card and says a word, phrase, song lyric, or sound inspired by it. Every other player "
                "picks one of their own cards that best fits that clue, and all cards are shuffled face up. "
                "Players secretly vote on which card belongs to the Storyteller. If ALL or NONE guess it, "
                "the Storyteller scores 0 points; otherwise the Storyteller and correct guessers score 3 points."
            ),
            "number_of_players": "3 to 6 players (up to 12 in Odyssey)",
            "components": [
                "84 large surreal artwork cards",
                "Scoring track with wooden rabbit tokens",
                "Numbered voting tokens",
            ],
            "game_mechanics": [
                "Creative storytelling",
                "Goldilocks clue calibration (not too easy, not too hard)",
                "Hidden voting",
            ],
            "special_features": (
                "Unique scoring rule: if everybody guesses your card—or nobody does—you score zero points; "
                "gorgeous dreamy art with wooden bunny pawns."
            ),
            "keywords": [
                "dixit", "storyteller", "surreal art cards", "rabbit tokens",
                "not too obvious", "vote card", "imagination",
            ],
            "distinctive_clues": [
                "Players hold oversized cards painted with dreamlike, surreal artwork and move wooden bunny tokens",
                "The Storyteller gives a phrase or song clue for one card, and everyone else slips in a matching card to fool voters",
                "If everyone guesses the Storyteller's card—or nobody does—the Storyteller gets zero points",
            ],
        },
        {
            "game_name": "Azul",
            "alternative_names": ["Azul Tile Drafting"],
            "description": (
                "A tactile, colorful abstract drafting game where players pick groups of glazed mosaic "
                "tiles from shared factories to decorate a Portuguese palace wall."
            ),
            "gameplay_and_rules": (
                "In each round, round Factory display coasters hold 4 colorful resin tiles each. On a turn, "
                "take ALL tiles of one color from a Factory (pushing leftovers to the center) or from the "
                "center, placing them onto one row of your personal pattern board. Overflowing tiles fall to "
                "the floor line for negative points. At round end, completed rows move one tile onto the 5x5 "
                "wall grid, scoring adjacency points."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "100 colorful resin mosaic tiles (5 patterns/colors)",
                "9 circular Factory display coasters and cloth bag",
                "4 player boards with 5x5 wall grids and scoring cubes",
            ],
            "game_mechanics": [
                "Open tile drafting",
                "Pattern building",
                "Negative penalty overflow (broken tiles)",
            ],
            "special_features": (
                "Chunky glossy mosaic tiles; taking the first-player token from the center carries a -1 penalty; "
                "bonus points for completing full rows, columns, or all 5 tiles of one color."
            ),
            "keywords": [
                "azul", "mosaic tiles", "factory coasters", "5x5 wall",
                "tile drafting", "broken floor penalty", "portuguese",
            ],
            "distinctive_clues": [
                "Chunky, glossy mosaic tiles are arranged four at a time on round cardboard Factory coasters",
                "You must grab ALL tiles of one color from a coaster and push the remaining colors into the middle",
                "Extra tiles you cannot fit onto your rows fall onto the broken floor line and cost negative points",
            ],
        },
        {
            "game_name": "Splendor",
            "alternative_names": ["Splendor Gems"],
            "description": (
                "A sleek engine-building card game where Renaissance gem merchants collect heavy poker-chip "
                "gems to buy mine cards that grant permanent discounts and attract Nobles."
            ),
            "gameplay_and_rules": (
                "On a turn, choose one action: take 3 different gem tokens (emerald, sapphire, ruby, diamond, "
                "onyx), take 2 identical gem tokens (if 4+ remain), reserve a card with a gold wild token, "
                "or purchase a face-up gem card using tokens plus permanent gem bonuses from already-owned cards. "
                "Collecting exact sets of card bonuses automatically attracts Noble tiles (+3 points). "
                "First player to reach 15 prestige points triggers the final round."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "40 heavy poker-style gem tokens (5 colors + gold wilds)",
                "90 development cards across 3 tiers",
                "10 square Noble tiles",
            ],
            "game_mechanics": [
                "Engine building (permanent card discounts)",
                "Token collection (max 10 limit)",
                "Card reservation",
            ],
            "special_features": (
                "Weighted poker-chip gem tokens; buying cheap cards early lets you buy expensive tier-3 cards "
                "for free later; automatic Noble visits."
            ),
            "keywords": [
                "splendor", "gem tokens", "poker chips", "nobles", "discounts",
                "15 prestige points", "gold wild", "engine building",
            ],
            "distinctive_clues": [
                "Played with heavy poker-chip tokens representing emeralds, rubies, sapphires, diamonds, onyx, and wild gold",
                "Every card you buy gives a permanent gem discount toward future cards until expensive cards cost nothing",
                "Collecting the right card icons automatically earns visits from square Noble tiles on your way to 15 points",
            ],
        },
        {
            "game_name": "Carcassonne",
            "alternative_names": ["Carcassonne Tile Placement"],
            "description": (
                "A foundational tile-laying board game where players draw square landscape tiles to build "
                "a medieval French countryside of roads, walled cities, and monasteries, placing wooden 'meeples'."
            ),
            "gameplay_and_rules": (
                "Start with a single tile on the table. On each turn, draw one square terrain tile and attach "
                "it so roads connect to roads, cities to cities, and fields to fields. You may place one of "
                "your 7 wooden followers ('meeples') on the feature you just placed as a knight, thief, monk, "
                "or farmer. Whenever a city, road, or cloister is completed, the meeple scores points and "
                "returns to your supply; farmers stay lying down until game end."
            ),
            "number_of_players": "2 to 5 players",
            "components": [
                "72 square landscape tiles (roads, cities, monasteries, fields)",
                "40 wooden meeples (8 per color)",
                "Scoreboard track",
            ],
            "game_mechanics": [
                "Tile placement (carcassonne-style map building)",
                "Area majority via meeples",
                "Feature completion scoring",
            ],
            "special_features": (
                "Popularized the iconic wooden person-shaped piece called a 'meeple'; no fixed board—the "
                "map grows organically across the table every game."
            ),
            "keywords": [
                "carcassonne", "meeples", "square tiles", "roads cities monasteries",
                "farmers lying down", "medieval france", "tile laying",
            ],
            "distinctive_clues": [
                "There is no game board—players build a medieval map tile by tile by matching roads, city walls, and green fields",
                "You place little wooden person-shaped tokens ('meeples') onto roads, cities, or monasteries to claim points",
                "Farmers are placed lying flat on green fields and score at the very end for every finished city touching their field",
            ],
        },
        {
            "game_name": "Mahjong",
            "alternative_names": ["Mah-Jongg", "Chinese Tile Rummy"],
            "description": (
                "A traditional four-player Chinese tile game of skill and luck where players draw and "
                "discard engraved tiles to complete four melds and a pair."
            ),
            "gameplay_and_rules": (
                "Uses 144 tiles across three suits (Dots, Bamboo, Characters), plus Winds, Dragons, and "
                "Flowers. Tiles are stacked into a square 'Great Wall' before dealing 13 tiles per player. "
                "Players draw and discard (or claim discards by calling 'Chow', 'Pung', or 'Kong') to form "
                "4 sets of three/four (sequences or triplets) plus 1 identical pair ('eyes') to declare Mahjong."
            ),
            "number_of_players": "4 players (3 in some variants)",
            "components": [
                "144 thick engraved rectangular tiles (Dots, Bamboo, Characters, Winds, Dragons)",
                "2 dice and wind indicators",
            ],
            "game_mechanics": [
                "Set and sequence collection (tile rummy)",
                "Discard claiming (Chow, Pung, Kong)",
                "Wall-building deal",
            ],
            "special_features": (
                "Building four stacked tile walls into a square before dealing; calling out 'Pung!', 'Chow!', "
                "or 'Kong!' to snatch someone else's discard."
            ),
            "keywords": [
                "mahjong", "144 tiles", "bamboo dots characters", "winds dragons",
                "pung chow kong", "four melds and a pair",
            ],
            "distinctive_clues": [
                "Four players build a square wall out of 144 thick engraved rectangular tiles before dealing 13 each",
                "Suits feature Bamboo, Dots, and Chinese Characters alongside Winds and Red/Green/White Dragons",
                "Players shout 'Pung', 'Chow', or 'Kong' to steal discarded tiles and complete four sets plus a pair",
            ],
        },
        {
            "game_name": "Go",
            "alternative_names": ["Weiqi", "Baduk", "Igo"],
            "description": (
                "The ancient East Asian abstract board game of territorial encirclement played with "
                "black and white stones placed on the intersections of a 19x19 wooden grid."
            ),
            "gameplay_and_rules": (
                "Black plays first, placing stones one at a time on empty grid intersections (never moved "
                "afterward unless captured). Connected stones share 'liberties' (adjacent empty points). "
                "If a group loses its very last liberty by being completely surrounded, all stones in that "
                "group are captured and removed. The Ko rule prevents infinite immediate back-and-forth "
                "captures. Whoever controls the most territory plus captured prisoners wins."
            ),
            "number_of_players": "2 players",
            "components": [
                "19x19 wooden grid board (Goban; 9x9 or 13x13 for beginners)",
                "181 black stones and 180 white stones in bowls",
            ],
            "game_mechanics": [
                "Intersection placement",
                "Liberty encirclement capture",
                "Territory control",
            ],
            "special_features": (
                "Pieces are placed on line intersections rather than inside squares and stay fixed; "
                "'eyes' keep groups alive forever; famously conquered by AlphaGo."
            ),
            "keywords": [
                "go", "weiqi", "baduk", "19x19 grid", "intersections",
                "black and white stones", "liberties", "surround territory", "ko rule",
            ],
            "distinctive_clues": [
                "Black and white lens-shaped stones are placed on the line intersections of a 19x19 wooden grid",
                "Stones never move around—they stay where placed unless completely surrounded with zero empty adjacent points",
                "Two separate internal empty points ('two eyes') make a group permanently uncapturable",
            ],
        },
        {
            "game_name": "Sorry!",
            "alternative_names": ["Sorry", "Trouble (cousin game)"],
            "description": (
                "A classic family cross-and-circle race board game driven by drawing special instruction "
                "cards rather than dice, famous for bumping opponents straight back to Start."
            ),
            "gameplay_and_rules": (
                "Each player has 4 pawns starting in their Start area and races clockwise into their "
                "Safety Zone and Home. Instead of rolling dice, players draw cards (1, 2, 3, 4, 5, 7, 8, "
                "10, 11, 12, and 'Sorry!'). Card 4 moves backward, 7 splits between two pawns, 11 swaps places "
                "with an opponent, and the 'Sorry!' card lets a pawn leap from Start directly onto an "
                "opponent's pawn, sending them back to Start. Colored slide triangles zip pawns forward."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "Square track board with colored Slide tracks and Safety Zones",
                "16 pawns (4 each in red, blue, yellow, green)",
                "45-card action deck",
            ],
            "game_mechanics": [
                "Card-driven movement",
                "Pawn bumping and swapping",
                "Slide shortcuts",
            ],
            "special_features": (
                "Looks like Ludo but uses numbered instruction cards instead of dice; drawing the title card "
                "lets you apologize while kicking an opponent all the way back to Start."
            ),
            "keywords": [
                "sorry", "card driven ludo", "swap pawns", "slide",
                "move backward 4", "bump back to start",
            ],
            "distinctive_clues": [
                "A four-player colored pawn race similar to Ludo, except you draw numbered cards instead of rolling dice",
                "Drawing a 4 forces you to move backward, and 11 lets you swap places with an opponent's pawn",
                "Drawing the title card lets you bounce a pawn straight from Start onto an enemy pawn to send them home",
            ],
        },
        {
            "game_name": "Boggle",
            "alternative_names": ["Word Shake"],
            "description": (
                "A frantic 3-minute timed word-search game where players shake 16 letter cubes inside a "
                "covered tray and write down as many connected words as they can spot."
            ),
            "gameplay_and_rules": (
                "Shake the lidded 4x4 grid containing 16 six-sided letter dice and flip the 3-minute sand "
                "timer. Players silently hunt for 3+ letter words formed by chaining horizontally, vertically, "
                "or diagonally adjacent cubes without reusing a cube in the same word. When time ends, "
                "duplicate words found by multiple players are crossed out; only unique words score points."
            ),
            "number_of_players": "2 or more players",
            "components": [
                "4x4 plastic grid tray with dome cover",
                "16 letter dice (including a 'Qu' face)",
                "3-minute sand timer",
            ],
            "game_mechanics": [
                "Real-time speed pattern search",
                "Adjacent letter chaining",
                "Unique-word scoring",
            ],
            "special_features": (
                "Distinctive rattling sound of shaking the plastic dome; 'Qu' occupies a single die face; "
                "words found by two players cancel each other out."
            ),
            "keywords": [
                "boggle", "4x4 letter dice", "shake dome", "3 minute timer",
                "unique words", "qu cube", "word search",
            ],
            "distinctive_clues": [
                "You shake 16 letter cubes inside a noisy plastic dome so they settle into a 4x4 grid",
                "Everyone races a 3-minute sand timer writing down words traced through adjacent letters",
                "If another player wrote down the same word you found, both players cross it off and score zero for it",
            ],
        },
        {
            "game_name": "Pandemic",
            "alternative_names": ["Pandemic Cooperative"],
            "description": (
                "A landmark cooperative board game where all players act as disease-control specialists "
                "working together to cure four global outbreaks before humanity runs out of time."
            ),
            "gameplay_and_rules": (
                "Players take unique roles (Medic, Scientist, Dispatcher, Researcher) and travel across a "
                "connected world map. Each turn, spend 4 actions to fly, drive, treat colored disease cubes, "
                "share research cards, or discover one of 4 cures. Between turns, an Infection deck adds "
                "cubes to cities; if a city would get a 4th cube, an Outbreak spreads cubes to all neighbors. "
                "Everyone wins together if all 4 cures are found, or loses together after 8 outbreaks."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "World map board with 48 connected cities",
                "96 colored disease cubes (blue, yellow, black, red)",
                "Role cards, Player cards (with Epidemic cards), Infection deck",
                "Research station miniatures and cure vials",
            ],
            "game_mechanics": [
                "Fully cooperative play (players vs board)",
                "Action point allowance (4 actions)",
                "Escalating infection deck reshuffle",
            ],
            "special_features": (
                "Nobody plays against each other—everyone wins or loses as one team; dreaded Epidemic "
                "cards put already-infected cities right back on top of the deck."
            ),
            "keywords": [
                "pandemic", "cooperative", "disease cubes", "4 cures",
                "outbreak", "medic scientist", "epidemic card",
            ],
            "distinctive_clues": [
                "All players work on the same team as specialists like Medic and Scientist to save the world",
                "Colored plastic cubes pile onto cities across a world map, causing chain-reaction Outbreaks if a 4th cube lands",
                "Drawing an Epidemic card reshuffles the discard pile right back onto the top of the Infection deck",
            ],
        },
        {
            "game_name": "7 Wonders",
            "alternative_names": ["Seven Wonders"],
            "description": (
                "A simultaneous card-drafting civilization game across three Ages where players build "
                "ancient cities and monumental Wonders alongside their left and right neighbors."
            ),
            "gameplay_and_rules": (
                "Each player receives an ancient Wonder board (e.g., Giza, Rhodes, Babylon) and a hand "
                "of 7 Age cards. Simultaneously, every player picks one card to play (or tuck under their "
                "Wonder, or discard for coins) and passes the remaining hand to a neighbor. Over Ages I, "
                "II, and III, players balance resources, science symbols, military shields (comparing only "
                "with immediate neighbors), guilds, and Wonder stages."
            ),
            "number_of_players": "2 to 7 players",
            "components": [
                "7 double-sided ancient Wonder boards",
                "Age I, II, and III card decks",
                "Coins, Military Victory/Defeat tokens",
            ],
            "game_mechanics": [
                "Simultaneous card drafting (pick and pass)",
                "Neighbor-only trade and military comparison",
                "Multi-path scoring",
            ],
            "special_features": (
                "Scales cleanly up to 7 players in ~30 minutes because everyone picks cards at the exact "
                "same time; you only fight and trade with the two players sitting directly beside you."
            ),
            "keywords": [
                "7 wonders", "card drafting", "pick and pass", "ancient wonders",
                "neighbors", "three ages", "science military",
            ],
            "distinctive_clues": [
                "Everyone simultaneously picks one card from a 7-card hand and passes the rest to their neighbor",
                "Each player develops an ancient Wonder like the Pyramids of Giza or Colossus of Rhodes across three Ages",
                "Military strength and resource trading only ever matter with the two players sitting right next to you",
            ],
        },
        {
            "game_name": "Coup",
            "alternative_names": ["Coup Card Game"],
            "description": (
                "A lightning-fast hidden-role bluffing card game where players start with two secret "
                "character cards and can claim ANY role's power until somebody dares to challenge them."
            ),
            "gameplay_and_rules": (
                "Each player has 2 face-down influence cards (from Duke, Assassin, Captain, Ambassador, "
                "Contessa) and 2 coins. On your turn, take a basic action (Income, Foreign Aid, or Coup "
                "for 7 coins) or claim any character action (like Duke taking 3 coins or Assassin paying 3 "
                "to eliminate someone)—even if you don't actually hold that card! Any opponent can Challenge "
                "you; the loser of the challenge flips and loses one of their two cards forever."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "15 character influence cards (3 each of 5 roles)",
                "Coins and player reference cards",
            ],
            "game_mechanics": [
                "Bluffing and hidden roles",
                "Challenge-based elimination",
                "Resource thresholds (10-coin forced Coup)",
            ],
            "special_features": (
                "Everyone can pretend to be the Duke on turn one; paying 7 coins launches an unblockable "
                "Coup; losing both hidden cards knocks you out."
            ),
            "keywords": [
                "coup", "duke assassin contessa", "two face down cards",
                "bluff any role", "7 coins coup", "challenge",
            ],
            "distinctive_clues": [
                "You hold only two face-down character cards—Duke, Assassin, Captain, Ambassador, or Contessa",
                "On your turn you can claim ANY role's special ability even if you don't own the card, risking a challenge",
                "Collecting 7 coins lets you launch an unblockable attack to eliminate one opponent card",
            ],
        },
        {
            "game_name": "Werewolf",
            "alternative_names": ["Mafia", "One Night Ultimate Werewolf"],
            "description": (
                "A classic social deduction party game dividing a group into secret Villagers and hidden "
                "Werewolves (or Mafia) alternating between secret night actions and daytime accusations."
            ),
            "gameplay_and_rules": (
                "A moderator deals secret role cards. At 'Night', everyone closes their eyes; the moderator "
                "wakes Werewolves silently to pick a victim, then wakes special roles like the Seer (peeks "
                "at one player's identity) and Doctor (protects someone). At 'Day', everyone opens their eyes, "
                "learns who was eliminated, and debates who is lying before voting to eliminate one suspect."
            ),
            "number_of_players": "6 to 20+ players",
            "components": [
                "Secret role cards (Werewolf/Mafia, Villager, Seer/Detective, Doctor)",
                "Moderator script (optional app in One Night version)",
            ],
            "game_mechanics": [
                "Social deduction",
                "Night/Day phase asymmetry",
                "Majority voting and persuasion",
            ],
            "special_features": (
                "Everyone closes their eyes at night while secret killers silently point at a victim; "
                "intense daytime arguments and finger-pointing."
            ),
            "keywords": [
                "werewolf", "mafia", "social deduction", "close eyes night",
                "seer doctor", "vote out", "party game",
            ],
            "distinctive_clues": [
                "Everyone closes their eyes during the 'Night' phase while hidden killers silently choose a victim",
                "A Seer or Detective wakes secretly to check one player's true alignment while a Doctor tries to save someone",
                "At 'Day', survivors argue and vote out whoever they suspect is lying",
            ],
        },
        {
            "game_name": "The Game of Life",
            "alternative_names": ["Life"],
            "description": (
                "A nostalgic family board game simulating a person's life journey from college and career "
                "to marriage, kids, houses, and retirement, famous for its spinning numbered wheel."
            ),
            "gameplay_and_rules": (
                "Players drive tiny plastic cars holding pink and blue peg passengers along a winding 3D "
                "highway board by spinning a built-in numbered wheel (1–10). Choose between College or Career "
                "at the start, earn salaries on Payday spaces, get married, add peg children to your car, "
                "buy a home, invest in stocks, and retire at Millionaire Estates or Countryside Acres. "
                "Player with the highest net worth wins."
            ),
            "number_of_players": "2 to 4 players (up to 6)",
            "components": [
                "3D board with plastic mountains, bridges, buildings, and spinning 1–10 wheel",
                "Plastic car pawns with pink and blue people pegs",
                "Career, House, Action/LIFE cards, and play money",
            ],
            "game_mechanics": [
                "Spin and move",
                "Branching life-path choices",
                "Income and asset accumulation",
            ],
            "special_features": (
                "Plastic cars that fill up with pink and blue peg spouses/kids; iconic clicking 1–10 spinner "
                "wheel mounted directly on the board."
            ),
            "keywords": [
                "game of life", "plastic cars", "pink and blue pegs", "spinner wheel",
                "college career marriage", "payday", "retirement",
            ],
            "distinctive_clues": [
                "You drive a tiny plastic car around a 3D road board and add pink or blue pegs as you marry and have kids",
                "Instead of dice, you flick a loud clicking spinner wheel numbered 1 to 10",
                "You choose between College or Career early on and eventually retire to Millionaire Estates",
            ],
        },
        {
            "game_name": "Yahtzee",
            "alternative_names": ["Yacht", "Generala (similar)"],
            "description": (
                "A classic five-dice push-your-luck scoring game where players roll up to three times "
                "per turn to fill 13 poker-like scorecard categories."
            ),
            "gameplay_and_rules": (
                "On each of 13 turns, roll 5 six-sided dice, set aside any keepers, and re-roll the rest "
                "up to two more times. Score the final combination in one open box on your scorecard: "
                "Upper Section (Ones through Sixes, aiming for 63+ for a 35-point bonus) or Lower Section "
                "(3 of a Kind, 4 of a Kind, Full House, Small Straight, Large Straight, Chance, and "
                "50-point Yahtzee for five identical dice)."
            ),
            "number_of_players": "1 or more players",
            "components": [
                "5 six-sided dice and dice shaker cup",
                "Scorecards and pens",
            ],
            "game_mechanics": [
                "Re-roll press-your-luck",
                "Category scorecard optimization",
                "Poker-hand dice combinations",
            ],
            "special_features": (
                "Rolling five of the exact same number scores 50 points ('Yahtzee!'); extra Yahtzees "
                "earn a 100-point bonus."
            ),
            "keywords": [
                "yahtzee", "five dice", "three rolls", "full house straight",
                "scorecard", "five of a kind", "50 points",
            ],
            "distinctive_clues": [
                "You roll 5 dice out of a shaker cup and can keep some while re-rolling others up to twice per turn",
                "Scores are written into 13 boxes including Full House, Large Straight, Chance, and Five of a Kind",
                "Getting all five dice showing the same number scores 50 points",
            ],
        },
        {
            "game_name": "Twister",
            "alternative_names": ["Pretzel Game"],
            "description": (
                "An energetic physical party mat game where a spinner commands players to place specific "
                "hands and feet onto colored circles without falling over."
            ),
            "gameplay_and_rules": (
                "A large vinyl mat displays four rows of six colored circles (red, yellow, blue, green). "
                "A referee spins the arrow split into Left Hand, Right Hand, Left Foot, and Right Foot "
                "pointing to one of the four colors. Players must move the announced limb to a vacant "
                "matching circle without letting an elbow, knee, or torso touch the mat. Last player "
                "remaining upright wins."
            ),
            "number_of_players": "2 to 4+ players",
            "components": [
                "Large plastic floor mat with 24 colored circles",
                "Spinner board with limb-and-color quadrants",
            ],
            "game_mechanics": [
                "Physical balance and flexibility",
                "Spinner directives",
                "Last-person-standing elimination",
            ],
            "special_features": (
                "Played directly on the floor as a human pretzel; knees or elbows touching the vinyl mat "
                "eliminates you immediately."
            ),
            "keywords": [
                "twister", "floor mat", "colored circles", "left hand right foot",
                "spinner", "balance", "fall over",
            ],
            "distinctive_clues": [
                "Played barefoot on a giant white vinyl floor mat covered in rows of red, yellow, blue, and green circles",
                "A spinner tells you whether to put your Left Hand or Right Foot onto a specific color",
                "Players tangle over each other until knees or elbows hit the mat",
            ],
        },
        {
            "game_name": "Operation",
            "alternative_names": ["Doctor Tweezers Game"],
            "description": (
                "A classic children's electronic dexterity game where players use metal tweezers to "
                "extract funny plastic ailments from a patient without touching the metal edges."
            ),
            "gameplay_and_rules": (
                "Players draw Doctor cards naming a comical anatomical part (like 'Funny Bone', 'Charlie "
                "Horse', or 'Butterflies in Stomach') located inside cavities of patient Cavity Sam. "
                "Using connected metal tweezers, carefully lift the tiny plastic piece out without touching "
                "the metal rim. Touching the edge completes the circuit, flashing Sam's red nose and "
                "sounding a loud electric buzz!"
            ),
            "number_of_players": "1 or more players",
            "components": [
                "Battery-powered game board with patient Cavity Sam and metal-lined cavities",
                "Wired metal tweezers",
                "12+ plastic ailment pieces and Doctor/Specialist cards",
            ],
            "game_mechanics": [
                "Steady-hand dexterity",
                "Electric buzzer penalty",
            ],
            "special_features": (
                "Patient's red bulb nose lights up and buzzes loudly whenever unsteady hands graze the metal rim."
            ),
            "keywords": [
                "operation", "tweezers", "red nose buzz", "cavity sam",
                "steady hand", "plastic bones", "doctor kids game",
            ],
            "distinctive_clues": [
                "You use metal tweezers to carefully pull tiny plastic pieces like 'Funny Bone' out of holes in a cartoon patient",
                "Touching the metal sides of a hole sets off a loud electric buzzer and lights up the patient's red nose",
                "Rewards a steady hand and calm nerves",
            ],
        },
        {
            "game_name": "Stratego",
            "alternative_names": ["Battlefield Secret Ranks"],
            "description": (
                "A classic two-player hidden-information war game of capturing the enemy's Flag while "
                "concealing your soldiers' ranks on upright stand-up pieces."
            ),
            "gameplay_and_rules": (
                "Played on a 10x10 grid split by two central lakes. Each player secretly arranges 40 upright "
                "pieces facing only themselves—ranks 1 (Spy) to 10 (Marshal), plus immobile Bombs and 1 Flag. "
                "Players march pieces step by step; when attacking an enemy piece, both reveal ranks and the "
                "higher rank wins. Special rules: Miners (3) defuse Bombs, Scouts (2) sprint across straight "
                "lines, and the Spy (1) defeats the top Marshal (10) if attacking first. Capturing the Flag wins."
            ),
            "number_of_players": "2 players",
            "components": [
                "10x10 battlefield board with two central impassable lakes",
                "80 upright pieces (40 red, 40 blue) printed on one side only",
            ],
            "game_mechanics": [
                "Hidden piece identity",
                "Secret initial formation",
                "Rock-paper-scissors special unit counters",
            ],
            "special_features": (
                "Only you can see your own pieces' ranks; Bombs blow up everything except Miners; "
                "weakest Spy can assassinate the strongest Marshal."
            ),
            "keywords": [
                "stratego", "capture the flag", "hidden ranks", "bombs and miners",
                "marshal spy", "two lakes", "upright pieces",
            ],
            "distinctive_clues": [
                "40 upright red and blue pieces face toward their owner so the opponent cannot see each soldier's rank",
                "Immobile Bombs destroy any attacker except Miners, and the weakest Spy can defeat the strongest Marshal",
                "The battlefield is a 10x10 grid with two impassable lakes in the middle and a hidden Flag to capture",
            ],
        },
        {
            "game_name": "2048",
            "alternative_names": ["Threes (precursor)"],
            "description": (
                "A single-player sliding number-tile puzzle where powers of two merge together on a 4x4 "
                "grid toward creating the 2048 tile."
            ),
            "gameplay_and_rules": (
                "Start with two 2-or-4 tiles on a 4x4 grid. Slide all tiles simultaneously up, down, left, "
                "or right; every pair of equal adjacent tiles colliding in the slide direction merges into "
                "their sum (2+2=4, 4+4=8, up to 2048). After every valid slide, a new 2 or 4 tile spawns "
                "in an empty cell. Game ends when the grid fills with no legal merges."
            ),
            "number_of_players": "1 player",
            "components": [
                "4x4 sliding grid (physical wooden/magnetic board or digital puzzle)",
                "Numbered tiles in powers of 2 (2, 4, 8, ... 2048)",
            ],
            "game_mechanics": [
                "Simultaneous directional slide",
                "Doubling tile merge",
                "Corner-anchoring puzzle",
            ],
            "special_features": (
                "Keeping your highest-value tile locked in one corner; famously addictive doubling progression."
            ),
            "keywords": [
                "2048", "4x4 grid", "powers of two", "merge tiles", "slide puzzle",
            ],
            "distinctive_clues": [
                "On a 4x4 grid, sliding tiles merges matching numbers like 2+2 into 4 and 64+64 into 128",
                "A new 2 or 4 spawns in an empty spot after every slide until the board locks up",
                "The goal is to merge all the way up to the tile numbered 2048",
            ],
        },
        {
            "game_name": "Housie / Bingo (75-Ball)",
            "alternative_names": ["American Bingo", "B-I-N-G-O"],
            "description": (
                "The 5x5 lettered B-I-N-G-O grid number-calling game where matching a line of five "
                "squares including a center FREE space wins."
            ),
            "gameplay_and_rules": (
                "Each card has a 5x5 grid headed B-I-N-G-O with numbers 1–75 (15 per letter column) and "
                "a central FREE square. A caller draws balls like 'B-12' or 'O-68'. Players daub matching "
                "numbers until someone completes a horizontal, vertical, or diagonal line (or blackout) "
                "and shouts 'BINGO!'."
            ),
            "number_of_players": "2 to 100+ players",
            "components": [
                "5x5 B-I-N-G-O cards with center FREE square",
                "75 numbered balls (B1–O75) and cage/spinner",
            ],
            "game_mechanics": [
                "Random ball draw",
                "5x5 line completion",
            ],
            "special_features": (
                "Distinct from Indian 90-ball Tambola because cards are 5x5 squares labeled B-I-N-G-O "
                "with a FREE center space and numbers only up to 75."
            ),
            "keywords": [
                "bingo", "75 ball", "free center square", "5x5 card",
                "b i n g o", "dauber", "shout bingo",
            ],
            "distinctive_clues": [
                "Square 5x5 cards have the letters B-I-N-G-O across the top and a 'FREE' space right in the center",
                "Numbers only go from 1 to 75, called with letters like 'G-52' or 'B-7'",
                "Players cover five in a row horizontally, vertically, or diagonally and yell 'Bingo!'",
            ],
        },
        {
            "game_name": "Memory",
            "alternative_names": ["Concentration", "Pairs", "Pelmanism"],
            "description": (
                "A classic visual recall card game where a grid of face-down matching picture cards is "
                "flipped two at a time to collect identical pairs."
            ),
            "gameplay_and_rules": (
                "Lay all cards face down in neat rows. On a turn, flip over two cards. If they match, "
                "keep the pair and immediately take another turn. If they don't match, flip both back "
                "face down in their exact original spots. Players remember card positions until all pairs "
                "are claimed; most pairs wins."
            ),
            "number_of_players": "1 to 6 players",
            "components": [
                "Deck of matching picture card pairs (or a standard 52-card deck)",
            ],
            "game_mechanics": [
                "Spatial memory recall",
                "Pair matching",
            ],
            "special_features": (
                "Rules require leaving unmatched cards in the exact same grid spot when flipping back over; "
                "children frequently outperform adults."
            ),
            "keywords": [
                "memory", "concentration", "flip two cards", "matching pairs",
                "face down grid", "recall",
            ],
            "distinctive_clues": [
                "Dozens of cards lie face down in neat rows and columns while players flip two per turn",
                "If the two flipped cards match, you keep them and go again; otherwise turn them back over in place",
                "Purely tests your visual memory of where earlier flipped cards were sitting",
            ],
        },
        {
            "game_name": "Sushi Go!",
            "alternative_names": ["Sushi Go Party!"],
            "description": (
                "A cute, fast card-drafting game where players pick passing sushi dish cards to build "
                "high-scoring combinations like Tempura pairs, Sashimi trios, and Puddings."
            ),
            "gameplay_and_rules": (
                "Over 3 rounds, players hold a hand of illustrated sushi cards, simultaneously pick one "
                "card to keep face down, reveal together, and pass the remaining hand to the left. "
                "Tempura scores 5 per pair, Sashimi scores 10 per trio, Dumplings scale exponentially, "
                "Wasabi triples the next Nigiri played, and Puddings score/penalize at the end of Round 3."
            ),
            "number_of_players": "2 to 5 players",
            "components": [
                "108 cute kawaii-illustrated sushi cards in a tin box",
            ],
            "game_mechanics": [
                "Simultaneous pick-and-pass drafting",
                "Set collection",
            ],
            "special_features": (
                "Playful kawaii sushi artwork inside a square tin; Chopsticks card lets you grab two dishes "
                "at once on a later pass; Pudding end-of-game majority."
            ),
            "keywords": [
                "sushi go", "card drafting tin", "tempura sashimi", "wasabi nigiri",
                "pudding", "pick and pass", "cute food cards",
            ],
            "distinctive_clues": [
                "Packaged in a square metal tin with cute cartoon sushi dishes like Tempura, Sashimi, and Nigiri",
                "Everyone picks one card simultaneously and passes the rest of their hand around the table",
                "Wasabi cards triple the value of the next Nigiri placed on top, and Puddings count at the very end",
            ],
        },
        {
            "game_name": "Wavelength",
            "alternative_names": ["The Spectrum Party Game"],
            "description": (
                "A clever mind-reading team party game where a Psychic gives a clue on a binary spectrum "
                "(like Hot–Cold) so teammates turn a hidden dial to match a secret target slice."
            ),
            "gameplay_and_rules": (
                "A plastic circular wheel device hides a target bullseye behind a shutter screen. The Psychic "
                "peeks at the target position, closes the shutter, and draws a spectrum card (e.g., "
                "'Underrated — Overrated' or 'Useless — Useful'). They give one clue matching where the "
                "target sits along that scale. Teammates debate and spin the red dial needle to guess, while "
                "opponents bet Left or Right before the shutter opens."
            ),
            "number_of_players": "2 to 12 players",
            "components": [
                "Plastic dial device with rotating wheel, shutter screen, and red needle",
                "Double-sided spectrum cards",
            ],
            "game_mechanics": [
                "Spectrum clue calibration",
                "Team consensus debate",
                "Left/Right opponent betting",
            ],
            "special_features": (
                "Physical plastic half-circle dial with a sliding shutter hiding a colored 2-3-4 point wedge."
            ),
            "keywords": [
                "wavelength", "spectrum dial", "hot to cold", "psychic clue",
                "needle wheel", "shutter", "party game",
            ],
            "distinctive_clues": [
                "Features a standing plastic half-circle dial with a needle and a shutter hiding a secret colored wedge",
                "A Psychic sees where the target sits on a scale like 'Hot–Cold' or 'Bad Habit–Good Habit' and gives one clue",
                "Teammates argue over where to point the red dial needle before sliding the screen open",
            ],
        },
        {
            "game_name": "Scythe",
            "alternative_names": ["Scythe Eurogame"],
            "description": (
                "An alternate-history 1920s Europe strategy board game combining resource farming, "
                "wooden worker meeps, giant combat mechs, and a six-star achievement race."
            ),
            "gameplay_and_rules": (
                "Each player controls a faction with asymmetric player mats pairing top-row and bottom-row "
                "actions (Produce, Move, Trade, Bolster paired with Upgrade, Deploy, Build, Enlist). "
                "You cannot repeat the exact same action column two turns in a row. Expand across hexes, "
                "build 4 mechs, gain popularity (which multiplies end-game scores), and race to place 6 stars."
            ),
            "number_of_players": "1 to 5 players",
            "components": [
                "Large hex map of 1920s Europa with central Factory",
                "Plastic mech and hero miniatures, wooden workers and resources",
                "Dual-layer faction and action mats, combat dials",
            ],
            "game_mechanics": [
                "Action selection (paired top/bottom rows)",
                "Engine optimization",
                "Area control with hidden combat dials",
            ],
            "special_features": (
                "Despite giant mechs on the box, it is largely an economic efficiency puzzle rather than "
                "constant war; popularity track scales all final scoring; hidden 0–7 combat wheels."
            ),
            "keywords": [
                "scythe", "1920s mechs", "six stars", "popularity multiplier",
                "hex map factory", "combat dial", "dual layer mat",
            ],
            "distinctive_clues": [
                "Set in an alternate 1920s Europe where farmers work alongside giant diesel-powered mechs",
                "Players pair top-row and bottom-row actions on dual-layer boards and cannot pick the same column twice in a row",
                "The game ends immediately when any player places their 6th Star, multiplied by their Popularity track",
            ],
        },
        {
            "game_name": "Wingspan",
            "alternative_names": ["Wingspan Bird Game"],
            "description": (
                "An engine-building board game of attracting colorful birds into three wildlife habitats "
                "using a wooden birdhouse dice tower and tiny pastel egg tokens."
            ),
            "gameplay_and_rules": (
                "Over 4 rounds (with decreasing actions: 8, 7, 6, 5), choose to play a Bird card into "
                "Forest, Grassland, or Wetland habitats, OR activate a habitat row from right to left to "
                "gain food dice from the birdhouse, lay miniature eggs, or draw bird cards. Playing birds "
                "triggers chain reactions of brown 'when activated' powers across your mat."
            ),
            "number_of_players": "1 to 5 players",
            "components": [
                "Cardboard birdhouse dice tower and 5 wooden food dice",
                "170 illustrated bird cards with real ornithology facts",
                "Pastel miniature egg tokens and 5 habitat mats",
            ],
            "game_mechanics": [
                "Card-driven engine building",
                "Right-to-left row activation",
                "Multi-round goal scoring",
            ],
            "special_features": (
                "Iconic cardboard birdhouse dice tower; pastel speckled egg miniatures; zero direct "
                "attack—peaceful nature theme with real bird facts on every card."
            ),
            "keywords": [
                "wingspan", "birdhouse dice tower", "pastel eggs", "bird cards",
                "forest grassland wetland", "engine building",
            ],
            "distinctive_clues": [
                "Includes a 3D cardboard birdhouse that acts as a dice tower for wooden berry, worm, and seed dice",
                "You place illustrated bird cards into Forest, Grassland, and Wetland rows and fill them with tiny pastel eggs",
                "Activating a row triggers every bird's power in that row from right to left",
            ],
        },
        {
            "game_name": "Dominion",
            "alternative_names": ["Dominion Deckbuilder"],
            "description": (
                "The original deck-building card game where every player starts with an identical weak "
                "10-card deck and buys stronger Kingdom cards from a central market to cycle into their deck."
            ),
            "gameplay_and_rules": (
                "Everyone starts with 7 Coppers and 3 Estates, shuffling and drawing 5 cards. On your turn: "
                "play 1 Action card, Buy 1 card from 10 available Kingdom piles or Victory/Treasure cards, "
                "and discard everything—including newly bought cards—into your discard pile. When your "
                "draw pile runs out, shuffle your discard pile to recycle stronger cards into future hands."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "500 cards (Treasure, Victory, Curse, and 25 Kingdom sets—10 used per game)",
            ],
            "game_mechanics": [
                "Deck building",
                "Action-Buy-Cleanup loop",
                "Deck dilution via Victory cards",
            ],
            "special_features": (
                "Invented the deck-building genre; Victory cards (Estate, Duchy, Province) give points "
                "at the end but clog your hand as useless dead cards mid-game."
            ),
            "keywords": [
                "dominion", "deck building", "copper estate province",
                "10 kingdom piles", "buy into discard", "shuffle deck",
            ],
            "distinctive_clues": [
                "Everyone begins with an identical 10-card deck of 7 Coppers and 3 Estates",
                "Cards you buy from 10 center piles go into your personal discard pile and get shuffled back into your deck",
                "Winning requires buying Province cards that give end-game points but clog up your 5-card hands",
            ],
        },
        {
            "game_name": "Mancala (Classic 6-Pit)",
            "alternative_names": ["Kalah", "Oware", "Bantumi"],
            "description": (
                "The internationally popular two-player 6-pit-per-side wooden seed-sowing board game "
                "with large end-zone stores ('Mancalas') at both ends."
            ),
            "gameplay_and_rules": (
                "A folding wooden board has two rows of 6 small pits and two large scoring stores on the "
                "left and right ends. Place 4 glass pebbles/stones in each of the 12 small pits. On your turn, "
                "scoop all stones from one of your pits and drop them counter-clockwise one by one (into "
                "your own store, skipping the opponent's). Landing your last stone in your own store grants "
                "an extra turn; landing in an empty pit on your side captures all opposite opponent stones."
            ),
            "number_of_players": "2 players",
            "components": [
                "Folding wooden board with 12 small pits and 2 large end stores",
                "48 colored glass gems or stones",
            ],
            "game_mechanics": [
                "Seed sowing (Kalah ruleset)",
                "Extra-turn store landing",
                "Opposite-pit capture",
            ],
            "special_features": (
                "Distinct from 7-pit Indian Pallanguzhi by having 6 small pits per row plus 2 large oval "
                "end stores and glass gems; landing in your store earns another turn."
            ),
            "keywords": [
                "mancala", "kalah", "glass gems", "six pits", "end store",
                "free turn", "capture opposite pit",
            ],
            "distinctive_clues": [
                "A wooden folding board with two rows of 6 small pits and two large oval scoring cups at each end",
                "You drop 48 glass pebbles one by one counter-clockwise; landing your last pebble in your big end cup gives a free turn",
                "Dropping your last pebble into an empty pit on your own side captures the opponent's pile directly across",
            ],
        },
        {
            "game_name": "Talisman",
            "alternative_names": ["Talisman: The Magical Quest Game"],
            "description": (
                "A classic fantasy roll-and-move adventure board game where heroes explore three concentric "
                "realms battling monsters and gathering gear to reach the Crown of Command."
            ),
            "gameplay_and_rules": (
                "Choose a fantasy character (Warrior, Wizard, Thief, Assassin) with Strength, Craft, and "
                "Lives. Roll a die to move left or right around the Outer, Middle, or Inner Regions, drawing "
                "Adventure cards and fighting monsters. Only after securing a Talisman artifact can you cross "
                "the Portal of Power into the deadly Inner Region to claim the Crown of Command."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "3-ring concentric fantasy map board",
                "Hero miniatures, Toad tokens, Strength/Craft cones, Adventure & Spell decks",
            ],
            "game_mechanics": [
                "Roll and move left/right",
                "RPG character leveling",
                "Concentric ring progression",
            ],
            "special_features": (
                "Getting turned into a weak Toad for 3 turns by spells; three concentric rings leading inward "
                "to the Crown of Command."
            ),
            "keywords": [
                "talisman", "crown of command", "three rings", "toad",
                "strength and craft", "fantasy adventure",
            ],
            "distinctive_clues": [
                "Heroes roll a die and choose left or right around three concentric fantasy rings—Outer, Middle, and Inner",
                "Bad luck or spells can literally turn your hero into a Toad who drops all their gear",
                "You must find a magical Talisman before entering the center to reach the Crown of Command",
            ],
        },
        {
            "game_name": "The Resistance: Avalon",
            "alternative_names": ["Avalon", "The Resistance"],
            "description": (
                "A no-elimination hidden-identity social deduction game set in King Arthur's court where "
                "secret spies sabotage missions and try to assassinate Merlin."
            ),
            "gameplay_and_rules": (
                "Players secretly receive Good (Arthur's loyal servants, including Merlin who knows who "
                "the spies are) or Evil (Mordred's minions). Over 5 Missions, a rotating Leader proposes a "
                "team and everyone votes publicly to approve or reject it. Approved teams secretly submit "
                "Success or Fail cards; even one Fail sabotages a mission. If Good wins 3 missions, Evil "
                "gets one last shot: if the Assassin correctly guesses who Merlin is, Evil steals the victory!"
            ),
            "number_of_players": "5 to 10 players",
            "components": [
                "Role cards (Merlin, Percival, Assassin, Morgana, Minions)",
                "Mission track boards and Success/Fail voting cards",
            ],
            "game_mechanics": [
                "Hidden traitor mission voting",
                "No player elimination",
                "End-game Merlin assassination twist",
            ],
            "special_features": (
                "Nobody is ever knocked out early; Merlin knows all Evil players but has to hide that "
                "knowledge or get assassinated at the end."
            ),
            "keywords": [
                "avalon", "resistance", "merlin", "assassin", "mission fail",
                "king arthur", "hidden traitor", "no elimination",
            ],
            "distinctive_clues": [
                "Set in King Arthur's court where teams go on 5 quests and secret traitors slip 'Fail' cards into the vote",
                "Merlin knows who every evil player is from the start, but must stay subtle",
                "Even if the good team wins 3 quests, the Evil Assassin can steal the win by guessing who Merlin is",
            ],
        },
        {
            "game_name": "Mysterium",
            "alternative_names": ["Tajemnicze Domostwo"],
            "description": (
                "A cooperative supernatural mystery game where a silent Ghost player hands abstract dream "
                "cards to psychic investigators to solve their own murder."
            ),
            "gameplay_and_rules": (
                "One player is the silent Ghost, who cannot speak a single word! Each psychic has a "
                "personal suspect, location, and object to deduce within 7 hours (rounds). Each round, the "
                "Ghost passes bizarre, surreal Vision cards to each psychic as clues. Psychics place crystal "
                "balls on the table cards they suspect, and can bet tokens on whether teammates guessed right. "
                "In the finale, everyone guesses the true culprit from a shared set of 3 visions."
            ),
            "number_of_players": "2 to 7 players",
            "components": [
                "84 surreal Vision cards and Ghost screen",
                "Suspect, Location, and Object cards",
                "Crystal ball tokens and 7-hour clock track",
            ],
            "game_mechanics": [
                "Silent asymmetric clue-giving",
                "Cooperative deduction (Dixit meets Clue)",
                "7-round timer",
            ],
            "special_features": (
                "Ghost player is completely mute and can only knock on the table once for yes or twice for no; "
                "blends Dixit-style dream art with Clue-style murder deduction."
            ),
            "keywords": [
                "mysterium", "silent ghost", "vision cards", "psychics",
                "crystal ball", "7 hours", "murder mystery",
            ],
            "distinctive_clues": [
                "One player acts as a completely mute Ghost who can only communicate by handing out bizarre dream-art cards",
                "Psychic teammates place crystal ball tokens on suspect, room, and weapon cards within 7 hours on a clock",
                "Like a cooperative cross between Clue and Dixit",
            ],
        },
        {
            "game_name": "Qwirkle",
            "alternative_names": ["Qwirkle Tile Game"],
            "description": (
                "An accessible abstract tile-laying game of building lines of wooden tiles that share "
                "either the same color or the same geometric shape without duplicates."
            ),
            "gameplay_and_rules": (
                "Each player holds 6 chunky black wooden tiles painted with 6 shapes in 6 colors. On a turn, "
                "lay 1 or more tiles in a single line on the table so every tile in a line shares all the same "
                "color (with no repeat shapes) or all the same shape (with no repeat colors). Score 1 point "
                "per tile in each line created or extended; completing a line of all 6 scores a 6-point 'Qwirkle' bonus."
            ),
            "number_of_players": "2 to 4 players",
            "components": [
                "108 chunky wooden tiles (6 shapes x 6 colors, 3 copies each)",
                "Cloth bag",
            ],
            "game_mechanics": [
                "Attribute-matching grid lines",
                "Tile shedding and bag draw",
            ],
            "special_features": (
                "Scrabble-like crossword intersections using shapes and colors instead of letters; "
                "a 6-tile line scores 12 points total."
            ),
            "keywords": [
                "qwirkle", "shapes and colors", "wooden tiles", "line of six",
                "no duplicates", "cloth bag",
            ],
            "distinctive_clues": [
                "Chunky black wooden tiles painted with 6 bright shapes (circle, star, diamond, clover, square, burst)",
                "You connect lines like Scrabble, where every row or column must be all one color or all one shape with zero repeats",
                "Completing a full 6-tile line earns a double bonus called a Qwirkle",
            ],
        },
        {
            "game_name": "Hanabi",
            "alternative_names": ["Fireworks Card Game"],
            "description": (
                "A mind-bending cooperative card game where you hold your cards facing OUTWARD so everyone "
                "else can see your hand while you cannot see your own cards!"
            ),
            "gameplay_and_rules": (
                "Players try to build five colorful firework piles from 1 to 5 in ascending order. The twist: "
                "you hold your 4 or 5 cards turned backward toward the rest of the table. Using limited "
                "shared clue tokens, teammates tell you either ALL cards of one color or ALL cards of one "
                "number in your hand (e.g., 'These two are both 1s'). Playing a wrong card triggers a Fuse "
                "token; 3 fuses explode the show and everyone loses."
            ),
            "number_of_players": "2 to 5 players",
            "components": [
                "50 firework cards (1–5 in 5 colors)",
                "8 blue clue tokens and 3 red fuse tokens",
            ],
            "game_mechanics": [
                "Outward-facing hidden hand",
                "Limited clue economy",
                "Cooperative ascending sequence",
            ],
            "special_features": (
                "You can see everyone else's cards except your own; you may only give clues pointing at "
                "one color OR one number at a time."
            ),
            "keywords": [
                "hanabi", "cards facing outward", "cant see own hand",
                "fireworks 1 to 5", "clue tokens", "three fuses",
            ],
            "distinctive_clues": [
                "You hold your cards backwards so everyone else at the table sees your hand while you are blind to it",
                "Teammates spend shared blue tokens to tell you only one color or one number in your hand",
                "Working together, you try to play five colored firework stacks in order from 1 to 5 without three mistakes",
            ],
        },
        {
            "game_name": "Sheriff of Nottingham",
            "alternative_names": ["Nottingham Contraband"],
            "description": (
                "A hilarious negotiation and bribery card game where merchants pack goods into snap-shut "
                "pouches and try to bluff—or bribe—a rotating Sheriff into letting contraband through."
            ),
            "gameplay_and_rules": (
                "Each round, one player is the Sheriff while others act as Merchants. Merchants secretly "
                "place 1 to 5 legal (Apples, Cheese, Bread, Chickens) or illegal Contraband cards inside a "
                "buttoned pouch and declare a single legal type and count ('Three Apples, Sheriff!'). "
                "Merchants can offer cash bribes. If the Sheriff opens the bag and finds contraband or a lie, "
                "they confiscate it and fine the merchant; if the merchant told the truth, the Sheriff pays!"
            ),
            "number_of_players": "3 to 5 players",
            "components": [
                "5 snap-button cloth merchant bags",
                "Legal goods and red Contraband cards",
                "Sheriff standee and gold coins",
            ],
            "game_mechanics": [
                "Bluffing and physical pouch sealing",
                "Bribery and negotiation",
                "Risk-reward inspection",
            ],
            "special_features": (
                "Snap-shut cloth bags that snap open dramatically during inspection; legal bribery with "
                "metal or cardboard coins while looking the Sheriff in the eye."
            ),
            "keywords": [
                "sheriff of nottingham", "snap bag", "contraband", "bribe",
                "apples cheese bread", "bluff inspection",
            ],
            "distinctive_clues": [
                "Players stuff cards into physical snap-button cloth bags and hand them to one player acting as Sheriff",
                "You declare only legal goods like '4 Cheeses', even if you stuffed high-value illegal Contraband inside",
                "You can openly offer cash bribes to convince the Sheriff not to snap your bag open",
            ],
        },
        {
            "game_name": "Love Letter",
            "alternative_names": ["Love Letter 2nd Edition"],
            "description": (
                "A tiny 16-card deduction micro-game where players hold just one card, draw one card, "
                "and play one card to knock out rivals and deliver a letter to the Princess."
            ),
            "gameplay_and_rules": (
                "Remove one secret card face down. Deal 1 card to each player. On your turn, draw 1 card "
                "(so you hold 2) and play 1 card, resolving its effect: Guard (1) guesses an opponent's card "
                "to eliminate them, Priest (2) peeks at a hand, Baron (3) compares values, Handmaid (4) "
                "protects for a turn, Prince (5) forces a discard, King (6) swaps hands, Countess (7) must "
                "be discarded with King/Prince, and Princess (8) knocks you out if discarded."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "16 to 21 character cards (numbered 1–8)",
                "Red velvet pouch and Tokens of Affection",
            ],
            "game_mechanics": [
                "Micro-hand management (draw 1, play 1)",
                "Card counting and elimination",
            ],
            "special_features": (
                "Entire game fits in a tiny velvet bag with barely 16–21 cards; holding only 1 card at a time; "
                "Princess (8) is highest to win at showdown but kills you if ever forced to discard it."
            ),
            "keywords": [
                "love letter", "16 cards", "velvet pouch", "princess 8",
                "guard guess", "hold one card", "draw one play one",
            ],
            "distinctive_clues": [
                "A micro-game in a red velvet bag played with roughly 16 cards numbered 1 (Guard) up to 8 (Princess)",
                "You only hold 1 card at a time—draw a second, play one of the two, and trigger its power",
                "Playing a Guard lets you guess someone else's card to knock them out, while discarding the Princess loses instantly",
            ],
        },
        {
            "game_name": "Camel Up",
            "alternative_names": ["Camel Cup"],
            "description": (
                "A chaotic, hilarious desert camel-racing betting game where colored wooden camels stack "
                "on top of one another and carry riders forward as a giant pyramid drops one die at a time."
            ),
            "gameplay_and_rules": (
                "Five colored wooden camels race around an Egyptian pyramid track. Players don't own a camel—"
                "instead, they bet on which camel will win the current leg or finish overall first/last! "
                "Rolling uses a cardboard pyramid shaker upside down to drop a single random colored die (1–3). "
                "If a camel lands on another camel, it stacks ON TOP of it, and whenever the bottom camel "
                "moves, it carries every camel piggybacking above it!"
            ),
            "number_of_players": "2 to 8 players",
            "components": [
                "Pop-up cardboard Pyramid dice shaker",
                "5 stackable wooden camels + crazy black/white reverse camels",
                "Betting tiles, race cards, and Egyptian coins",
            ],
            "game_mechanics": [
                "Piggyback stack movement",
                "Spectator betting (no player ownership)",
                "Pyramid randomizer",
            ],
            "special_features": (
                "Cardboard pyramid shaker that spits out one die per press; camels stacking three or four "
                "high piggyback style; nobody controls a specific camel."
            ),
            "keywords": [
                "camel up", "camels stack", "pyramid dice shaker", "betting race",
                "piggyback", "desert race",
            ],
            "distinctive_clues": [
                "You press a button on a cardboard pyramid to drop out one colored wooden die at a time",
                "Colored camels land on each other's backs and carry the whole piggybacking stack when the bottom camel moves",
                "Players don't own any camel—they just bet on who wins or comes dead last",
            ],
        },
        {
            "game_name": "Betrayal at House on the Hill",
            "alternative_names": ["Betrayal"],
            "description": (
                "A spooky haunted-house exploration game that begins cooperatively as investigators explore "
                "random rooms, until the 'Haunt' triggers and turns one player into a secret monster traitor."
            ),
            "gameplay_and_rules": (
                "Explorers move through Basement, Ground, and Upper floors by flipping random square room tiles. "
                "Whenever an Omen card is drawn, roll dice to check if 'The Haunt' begins. Once triggered, "
                "one of 50 different horror scenarios starts (vampires, zombies, shrinking explorers): "
                "the traitor reads the Traitor's Tome in another room while survivors read Secrets of Survival."
            ),
            "number_of_players": "3 to 6 players",
            "components": [
                "45 square room tiles across 3 floors",
                "6 painted explorer figures with plastic stat clips",
                "Traitor's Tome, Secrets of Survival, Omen/Event/Item decks, 8 custom dice",
            ],
            "game_mechanics": [
                "Dynamic tile exploration",
                "Mid-game traitor reveal (50 scenarios)",
                "Asymmetric secret rulebooks",
            ],
            "special_features": (
                "Two halves of the game feel completely different: cooperative exploration first, then one "
                "player leaves the room to read a secret monster rulebook."
            ),
            "keywords": [
                "betrayal", "haunted house", "the haunt", "traitor tome",
                "omen cards", "random rooms", "one traitor",
            ],
            "distinctive_clues": [
                "Explorers flip room tiles across a Basement, Ground, and Upper floor of a haunted mansion",
                "Drawing Omen cards eventually triggers 'The Haunt', turning one player into a traitor based on 50 horror scripts",
                "The traitor leaves the room to read their own secret rulebook while the survivors plan together",
            ],
        },
        {
            "game_name": "7 Wonders Duel",
            "alternative_names": ["Seven Wonders Duel"],
            "description": (
                "A tense two-player-only card-drafting duel featuring an overlapping pyramid of face-up "
                "and face-down cards and three distinct ways to win immediately."
            ),
            "gameplay_and_rules": (
                "Across three Ages, cards are laid out in overlapping pyramid/diamond structures where "
                "uncovered bottom cards become available to draft. Players take turns drafting a card to "
                "build their city, buy resources, or construct Wonders. You can win instantly by Military "
                "Supremacy (pushing the shield marker all the way into your rival's capital) or Scientific "
                "Supremacy (collecting 6 different science symbols), or by total Victory Points."
            ),
            "number_of_players": "2 players",
            "components": [
                "Military conflict track with shield token",
                "Age I, II, III small cards and Wonder cards",
                "Progress tokens and coins",
            ],
            "game_mechanics": [
                "Pyramid open-card drafting",
                "Tug-of-war military track",
                "Multiple instant-victory conditions",
            ],
            "special_features": (
                "Built strictly for 2 players; overlapping face-up/face-down card tableau; sudden-death "
                "military or 6-science-symbol instant victory."
            ),
            "keywords": [
                "7 wonders duel", "two player duel", "pyramid card layout",
                "tug of war military", "6 science symbols", "instant win",
            ],
            "distinctive_clues": [
                "A strictly two-player strategy game where cards are arranged in an overlapping pyramid of face-up and face-down rows",
                "Taking uncovered cards unlocks hidden cards behind them for your opponent",
                "You can win instantly via a tug-of-war Military track or by collecting 6 unique Science icons",
            ],
        },
        {
            "game_name": "Patchwork",
            "alternative_names": ["Patchwork Quilt Game"],
            "description": (
                "A cozy two-player polyomino puzzle game where players spend buttons and time to stitch "
                "Tetris-like fabric patches onto their personal 9x9 quilt board."
            ),
            "gameplay_and_rules": (
                "Tetris-shaped fabric patches lie in a big circle around a pawn. Players spend button currency "
                "to buy one of the next three patches ahead of the pawn and place it onto their 9x9 grid, "
                "advancing their time token on a spiral time track (whoever is further behind always takes the "
                "next turn!). Passing button icons on the time track pays out income; empty spaces left on "
                "your 9x9 quilt at the end cost -2 points each."
            ),
            "number_of_players": "2 players",
            "components": [
                "Two 9x9 quilt boards and central spiral time track",
                "33 Tetris-shaped fabric patch tiles",
                "Cardboard button tokens and wooden neutral pawn",
            ],
            "game_mechanics": [
                "Polyomino spatial puzzle",
                "Time-track turn order (trailing player moves)",
                "Button economy",
            ],
            "special_features": (
                "Whichever player is behind on the spiral time track keeps taking turns until overtaking; "
                "Tetris-like quilt fitting; buttons act as both money and victory points."
            ),
            "keywords": [
                "patchwork", "quilt", "tetris shapes", "buttons currency",
                "9x9 grid", "time track", "two player",
            ],
            "distinctive_clues": [
                "Two players fit Tetris-shaped cardboard fabric pieces onto personal 9x9 quilt boards",
                "Cardboard buttons act as both your money to buy patches and your final victory points",
                "Instead of alternating turns, whichever player's token is further behind on the time track always goes next",
            ],
        },
        {
            "game_name": "King of Tokyo",
            "alternative_names": ["Monster Yahtzee"],
            "description": (
                "A loud, punchy monster-brawling dice game where giant Kaiju stomp into Tokyo, "
                "rolling Yahtzee-style dice for claws, hearts, energy cubes, and victory stars."
            ),
            "gameplay_and_rules": (
                "Choose a giant monster cardboard standee (Cyber Kitty, Gigazaur, King) starting with "
                "10 Health and 0 Victory Points. Roll 6 custom black dice up to 3 times per turn showing "
                "1, 2, 3, Claws (attack), Hearts (heal), and Lightning (green energy cubes). Whoever sits "
                "inside Tokyo damages everyone outside—and everyone outside damages the monster in Tokyo "
                "(who cannot heal there, but earns points every turn). Win by hitting 20 Stars or being "
                "the last monster standing."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "Tokyo city board and 6 monster standees with health/VP dials",
                "6 custom green-engraved black dice",
                "Green translucent energy cubes and Power cards",
            ],
            "game_mechanics": [
                "Yahtzee-style 3-roll dice",
                "King of the Hill territory control",
                "Player elimination or 20-point race",
            ],
            "special_features": (
                "Monster inside Tokyo hits everyone else at once, cannot heal using Hearts, and can yield "
                "Tokyo after taking damage; translucent neon-green energy cubes."
            ),
            "keywords": [
                "king of tokyo", "giant monsters", "6 dice 3 rolls",
                "energy cubes", "20 stars", "kaiju", "claws hearts",
            ],
            "distinctive_clues": [
                "Players control giant movie monsters with dials for 10 Health and 20 Victory Points",
                "You roll 6 chunky black dice up to three times like Yahtzee for claws, hearts, lightning bolts, and numbers",
                "One monster stands inside Tokyo attacking everyone outside at once—and cannot heal until yielding Tokyo",
            ],
        },
        {
            "game_name": "Spot It!",
            "alternative_names": ["Dobble"],
            "description": (
                "A lightning-fast visual observation card game in a round tin where every pair of "
                "circular cards shares exactly ONE matching symbol."
            ),
            "gameplay_and_rules": (
                "Each circular card displays 8 colorful symbols (anchors, snowmen, lightning, ladybugs, "
                "eyes) in varying sizes. Thanks to projective geometry math, ANY two cards picked from the "
                "55-card deck share one—and ONLY one—identical symbol! Across 5 mini-games, players race "
                "simultaneously to spot and shout the matching icon first to grab or dump cards."
            ),
            "number_of_players": "2 to 8 players",
            "components": [
                "55 circular symbol cards inside a round metal tin",
            ],
            "game_mechanics": [
                "Real-time speed pattern recognition",
                "Simultaneous shouting",
            ],
            "special_features": (
                "Circular cards in a round yellow/purple tin; mathematical property guaranteeing any two "
                "cards share exactly one symbol in different sizes."
            ),
            "keywords": [
                "spot it", "dobble", "round cards", "round tin",
                "one matching symbol", "speed observation",
            ],
            "distinctive_clues": [
                "Packaged in a round metal tin filled with circular cards covered in tiny mismatched icons",
                "Any two cards in the entire deck always share one—and only one—matching symbol",
                "Everyone plays simultaneously, racing to shout out the single common picture between two cards",
            ],
        },
        {
            "game_name": "Scattergories",
            "alternative_names": ["Categories Game"],
            "description": (
                "A fast-paced creative word party game where players race a timer to write unique items "
                "starting with a rolled 20-sided letter for 12 categories."
            ),
            "gameplay_and_rules": (
                "Roll the 20-sided letter die (A–Z minus rare letters). Flip the sand timer and fill out "
                "a 12-item category list (e.g., 'Things in a kitchen', 'Indian snacks', 'Cartoon characters') "
                "where every answer must start with that rolled letter. Read answers aloud: duplicate "
                "answers written by another player cancel out, while clever alliterative answers score bonus points."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "20-sided alphabet die",
                "Category list cards, folders, answer pads, and sand timer",
            ],
            "game_mechanics": [
                "Timed category brainstorming",
                "All-match cancellation scoring",
            ],
            "special_features": (
                "20-sided giant alphabet die; double points for alliteration (e.g., 'Mickey Mouse' for M)."
            ),
            "keywords": [
                "scattergories", "20 sided letter die", "12 categories",
                "unique answers", "starting letter", "timer",
            ],
            "distinctive_clues": [
                "You roll a chunky 20-sided die printed with letters of the alphabet and start a sand timer",
                "Everyone frantically writes answers for 12 categories all starting with that single letter",
                "If two players wrote the same answer, both cross it out and only unique answers earn points",
            ],
        },
        {
            "game_name": "Phase 10",
            "alternative_names": ["Phase Ten Rummy"],
            "description": (
                "A rummy-style sequential card game where players must complete 10 specific progressive "
                "hand combinations in order—from two sets of 3 up to sets and runs of 9."
            ),
            "gameplay_and_rules": (
                "Uses a custom deck numbered 1–12 in four colors plus Wild and Skip cards. Every player "
                "must complete Phase 1 (2 sets of 3), then Phase 2 (1 set of 3 + 1 run of 4), all the way "
                "to Phase 10 (1 set of 5 + 1 set of 3). If you fail to lay down your current Phase before "
                "someone goes out, you stay stuck repeating that same Phase next round while others advance."
            ),
            "number_of_players": "2 to 6 players",
            "components": [
                "108-card deck (1–12 in 4 colors, 8 Wilds, 4 Skips)",
                "Phase reference cards",
            ],
            "game_mechanics": [
                "Sequential milestone contracts",
                "Rummy draw-and-discard",
                "Wild and Skip interference",
            ],
            "special_features": (
                "Made by the creators of UNO; players progress through 10 numbered Phases independently, "
                "so one player can be stuck on Phase 3 while another is on Phase 8."
            ),
            "keywords": [
                "phase 10", "ten phases", "sets and runs", "1 to 12 four colors",
                "wild skip", "rummy progression",
            ],
            "distinctive_clues": [
                "Numbered cards 1 to 12 in four colors plus Wild and Skip cards, similar to a mix of UNO and Rummy",
                "Everyone races through a checklist of 10 progressively harder Rummy combinations in strict order",
                "If a round ends before you complete your Phase, you get stuck repeating that same Phase next round",
            ],
        },
        {
            "game_name": "Trivial Pursuit",
            "alternative_names": ["Trivial Pursuit Classic"],
            "description": (
                "The iconic general-knowledge trivia board game where players travel around a spoked wheel "
                "track answering six categories of questions to collect six colored pie wedges."
            ),
            "gameplay_and_rules": (
                "Roll a die to move your round plastic pie holder around a wheel-shaped track with 6 spokes "
                "and 6 color-coded categories (Geography, Entertainment, History, Arts & Literature, Science "
                "& Nature, Sports & Leisure). Answering correctly on a headquarters space awards that color's "
                "plastic wedge. Once all 6 wedges fill your pie, head to the center hub and answer a final "
                "category chosen by opponents to win."
            ),
            "number_of_players": "2 to 6 players (or teams)",
            "components": [
                "Spoked wheel board",
                "6 round pie tokens with 36 colored plastic wedges",
                "Hundreds of 6-question trivia cards in boxes and 1 die",
            ],
            "game_mechanics": [
                "Roll and move",
                "Category trivia answering",
                "6-wedge set collection",
            ],
            "special_features": (
                "Iconic round pie-holder tokens that fill with six colored cheese-slice wedges."
            ),
            "keywords": [
                "trivial pursuit", "pie wedges", "6 trivia categories",
                "wheel board", "quiz", "general knowledge",
            ],
            "distinctive_clues": [
                "You move a round plastic pie piece around a wheel-shaped board to land on six colored categories",
                "Answering a headquarters question earns a colored plastic wedge that snaps inside your pie token",
                "Once your pie holds all six colored wedges, you move to the center hub for one final trivia question",
            ],
        },
        {
            "game_name": "5 Second Rule",
            "alternative_names": ["Five Second Rule"],
            "description": (
                "A high-pressure party timer game where players have just five seconds to blurt out "
                "three answers to a simple prompt before marble balls drop down a spiral timer."
            ),
            "gameplay_and_rules": (
                "A player draws a card such as 'Name 3 breeds of dogs' or 'Name 3 Bollywood movies' and "
                "immediately flips the 5-second twisted spiral timer filled with metal marbles. They must "
                "shout 3 valid answers before the balls reach the bottom with a rattling noise."
            ),
            "number_of_players": "3 or more players",
            "components": [
                "Twisted 5-second marble spiral timer",
                "Double-sided prompt cards and pawns",
            ],
            "game_mechanics": [
                "Extreme 5-second time pressure",
                "Rapid-fire naming",
            ],
            "special_features": (
                "Signature 'zooooop' rattling sound of steel balls spiraling down a clear 5-second tube."
            ),
            "keywords": [
                "5 second rule", "name 3 things", "spiral marble timer",
                "five seconds", "party game", "shout answers",
            ],
            "distinctive_clues": [
                "You flip a clear plastic tube filled with steel balls that swirl down in exactly 5 seconds",
                "You must blurt out three items matching a prompt like 'Name 3 yellow fruits' before the marbles hit bottom",
                "Simple questions feel wildly panicky under a five-second countdown",
            ],
        },
    ]


def build_knowledge_base(output_path: Path = DEFAULT_KB_PATH) -> list[dict[str, Any]]:
    """Validate and write the curated board game knowledge base to JSON."""
    games = get_curated_games()
    seen_names: set[str] = set()

    for idx, game in enumerate(games):
        missing = [field for field in REQUIRED_FIELDS if field not in game]
        if missing:
            raise ValueError(f"Game index {idx} missing fields: {missing}")
        name = game["game_name"].strip()
        if not name or name in seen_names:
            raise ValueError(f"Duplicate or empty game_name found: {name!r}")
        seen_names.add(name)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(games, fh, indent=2, ensure_ascii=False)

    return games


if __name__ == "__main__":
    saved_games = build_knowledge_base()
    print(f"Successfully generated {len(saved_games)} games in {DEFAULT_KB_PATH}")
