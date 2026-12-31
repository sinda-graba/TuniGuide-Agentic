-- Base relationnelle TuniGuide
-- ATTENTION : données de DÉMONSTRATION (établissements et tarifs fictifs).
PRAGMA foreign_keys = ON;

CREATE TABLE destinations (
    id      INTEGER PRIMARY KEY,
    nom     TEXT NOT NULL UNIQUE,
    region  TEXT NOT NULL CHECK (region IN ('Nord','Centre','Sud')),
    type    TEXT NOT NULL CHECK (type IN ('balnéaire','culturel','nature','désert'))
);

CREATE TABLE hebergements (
    id              INTEGER PRIMARY KEY,
    destination_id  INTEGER NOT NULL REFERENCES destinations(id),
    nom             TEXT NOT NULL,
    categorie       TEXT NOT NULL CHECK (categorie IN ('auberge','maison d''hôtes','hôtel 3*','hôtel 4*','hôtel 5*')),
    prix_nuit_tnd   REAL NOT NULL CHECK (prix_nuit_tnd > 0)   -- chambre double, par nuit
);

CREATE TABLE activites (
    id              INTEGER PRIMARY KEY,
    destination_id  INTEGER NOT NULL REFERENCES destinations(id),
    nom             TEXT NOT NULL,
    categorie       TEXT NOT NULL CHECK (categorie IN ('culture','nature','aventure','détente')),
    prix_tnd        REAL NOT NULL CHECK (prix_tnd >= 0),      -- par personne
    duree_heures    REAL NOT NULL CHECK (duree_heures > 0)
);
