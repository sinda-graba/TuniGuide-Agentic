-- Données FICTIVES de démonstration : ni tarifs réels, ni établissements existants.
INSERT INTO destinations (id, nom, region, type) VALUES
 (1,'Tunis','Nord','culturel'),
 (2,'Tabarka','Nord','nature'),
 (3,'Bizerte','Nord','balnéaire'),
 (4,'Hammamet','Nord','balnéaire'),
 (5,'Sousse','Centre','balnéaire'),
 (6,'Kairouan','Centre','culturel'),
 (7,'El Jem','Centre','culturel'),
 (8,'Djerba','Sud','balnéaire'),
 (9,'Tozeur','Sud','désert'),
 (10,'Douz','Sud','désert');

INSERT INTO hebergements (destination_id, nom, categorie, prix_nuit_tnd) VALUES
 (1,'Démo Dar Médina','maison d''hôtes',180), (1,'Démo Hôtel Capitale','hôtel 4*',260), (1,'Démo Auberge Centre','auberge',60),
 (2,'Démo Corail','hôtel 3*',140), (2,'Démo Gîte Forêt','maison d''hôtes',110),
 (3,'Démo Vieux Port','hôtel 3*',130), (3,'Démo Cap Blanc','hôtel 4*',210),
 (4,'Démo Jasmin','hôtel 4*',240), (4,'Démo Azur','hôtel 5*',420), (4,'Démo Sable','hôtel 3*',150),
 (5,'Démo Corniche','hôtel 4*',220), (5,'Démo Ribat','auberge',55),
 (6,'Démo Dar Aghlabide','maison d''hôtes',120), (6,'Démo Kairouan Inn','hôtel 3*',100),
 (7,'Démo Amphi','maison d''hôtes',95),
 (8,'Démo Lagon','hôtel 5*',390), (8,'Démo Houch','maison d''hôtes',160), (8,'Démo Palmes','hôtel 3*',135),
 (9,'Démo Oasis','hôtel 4*',200), (9,'Démo Dar Brique','maison d''hôtes',115),
 (10,'Démo Campement Dunes','auberge',90), (10,'Démo Porte du Désert','hôtel 3*',125);

INSERT INTO activites (destination_id, nom, categorie, prix_tnd, duree_heures) VALUES
 (1,'Visite guidée de la médina','culture',40,3), (1,'Visite du musée du Bardo','culture',15,3),
 (2,'Randonnée en forêt','nature',35,4), (2,'Initiation à la plongée','aventure',120,3),
 (3,'Balade autour du lac Ichkeul','nature',30,4), (3,'Tour du vieux port','culture',10,2),
 (4,'Journée hammam et spa','détente',90,3), (4,'Sortie en bateau','détente',70,4),
 (5,'Visite de la médina de Sousse','culture',25,2), (5,'Sports nautiques','aventure',80,2),
 (6,'Circuit de la Grande Mosquée','culture',20,3),
 (7,'Visite de l''amphithéâtre','culture',12,2),
 (8,'Excursion à l''île aux flamants','nature',60,6), (8,'Atelier de poterie à Guellala','culture',35,2),
 (9,'Excursion en 4x4 aux oasis de montagne','aventure',110,6), (9,'Promenade dans la palmeraie','nature',20,2),
 (10,'Méharée à dos de dromadaire','aventure',50,2), (10,'Nuit sous les étoiles','aventure',150,14);
