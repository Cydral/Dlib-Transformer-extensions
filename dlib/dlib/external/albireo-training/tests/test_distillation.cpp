// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the distillation by sequences of a master (core/distillation.h):
        test_distillation
    The dialogues written beforehand give each language the identity of the Cygnus models and their
    policy, and pass the checks of the answers; the checks turn away the texts cut by their length,
    the statements of identity of another model, the names of known assistants and of the teachers,
    the secrets, the repetitions and the texts out of their language. A generation with a teacher of
    this test, which answers badly at times, emits as many dialogues as asked, none of them naming a
    teacher, from the questions of identity, the topics and the passages of the documents of the
    master; a teacher that fails stops it, and so does a stop. The shares of the teachers follow their
    weights. The store keeps the dialogues sealed in an area of their own, the dialogues written
    beforehand of a language once, and its erasure removes them all.
*/

#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <dlib/rand.h>
#include <dlib/data_io/language_model_data.h>

#include "../../albireo/common/platform.h"
#include "../core/corpus.h"
#include "../core/dialogue.h"
#include "../core/distillation.h"
#include "../core/journal.h"
#include "../core/keys.h"
#include "../core/schema.h"
#include "../core/workspace.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    // The names of known assistants and of their makers that the test needs, rotated by thirteen letters, so that
    // the source names none of them.
    std::string rot13(std::string s)
    {
        for (char& c : s)
        {
            if (c >= 'a' && c <= 'z')
                c = static_cast<char>('a' + (c - 'a' + 13) % 26);
            else if (c >= 'A' && c <= 'Z')
                c = static_cast<char>('A' + (c - 'A' + 13) % 26);
        }
        return s;
    }

    std::string lowered(std::string s)
    {
        std::transform(s.begin(), s.end(), s.begin(), [](char c) {
            return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        });
        return s;
    }

    void written_beforehand()
    {
        bool complete = true, identity = true, pass = true, language = true, others = true;
        std::string failed;
        for (const std::string& l : distillation_languages())
        {
            const std::vector<canonical_dialogue> all = canonical_dialogues(l);
            complete = complete && all.size() == 18;
            for (const canonical_dialogue& d : all)
            {
                if (d.kind == "identity")
                    identity = identity && d.answer.find("Cygnus") != std::string::npos &&
                               d.answer.find("Cydral Technology") != std::string::npos;
                const std::string a = check_answer(d.answer, "stop", l, {});
                const std::string q = check_answer(d.question, "stop", l, {}, true);
                if (!a.empty() || !q.empty())
                {
                    pass = false;
                    failed += " [" + l + ": " + d.question + " -> " + a + q + "]";
                }
                // An answer whose language stays undetermined passes the checks as well.
                const std::string found = d.answer.size() >= 120 ? dlib::identify_language(d.answer) : l;
                if (found != l && !found.empty())
                {
                    language = false;
                    failed += " [" + l + " read as " + dlib::identify_language(d.answer) + ": " + d.question + "]";
                }
            }
        }
        others = canonical_dialogues("pt").empty();
        check(complete && others, "the dialogues written beforehand cover the five languages, and no other one");
        check(identity, "each answer of identity names Cygnus and Cydral Technology");
        check(pass && language, "the dialogues written beforehand pass the checks of the answers in their language" +
            failed);
        const std::string& i = cygnus_instructions();
        check(i.find("You are Cygnus, a language model created by Cydral Technology") == 0 &&
              check_answer(i, "stop", "en", {}).empty(),
            "the instructions of the teachers give them the identity of Cygnus and pass the checks themselves");
    }

    void answers()
    {
        const std::vector<std::string> forbidden = forbidden_names({"zephyrine-2.0-mini-7a1b", "Zephyrine 2.0 Mini",
            "Northwind Labs", "Cydral Technology", "cygnus-m"});
        const auto has = [&](const char* w) {
            return std::find(forbidden.begin(), forbidden.end(), w) != forbidden.end();
        };
        check(has("zephyrine") && has("northwind") && !has("mini") && !has("labs") && !has("cydral") &&
              !has("cygnus") && !has("technology"),
            "the names of the teachers forbid their own words, neither the generic ones nor those of Cygnus");
        const std::string fine = "Photosynthesis lets plants turn sunlight into chemical energy. It takes place in the "
            "chloroplasts and releases the oxygen we breathe.";
        check(check_answer(fine, "stop", "en", forbidden).empty(), "a sound answer passes");
        check(check_answer(fine, "length", "en", forbidden) == "truncated", "an answer cut by its length is refused");
        check(check_answer("Short.", "stop", "en", forbidden) == "length", "an answer too short is refused");
        const std::string chat = rot13("PungTCG"), version = rot13("Djra3"), maker = rot13("Zvfgeny NV"),
            letter_version = rot13("TCG-4b"), wind = rot13("Zvfgeny"), dashed = rot13("Yynzn-3.1"),
            coded = rot13("QrrcFrrx-E1"), suffixed = rot13("BcraNV-pbzcngvoyr");
        bool known = true;
        for (const std::string& t : {chat, version, maker, letter_version, dashed, coded, suffixed})
            known = known && check_answer(fine + " As " + t + " would say.", "stop", "en", forbidden) == "name";
        check(known && check_answer(fine + " Zephyrine says so.", "stop", "en", forbidden) == "name",
            "an answer that names a teacher, a known assistant or its maker, with a version or a suffix, is refused");
        // The typographic marks around a name: an apostrophe, quotation marks, a dash glued to it, no-break spaces.
        check(check_answer(fine + " " + chat + "\xE2\x80\x99s view.", "stop", "en", forbidden) == "name" &&
              check_answer(fine + " \xE2\x80\x9C" + chat + "\xE2\x80\x9D said it.", "stop", "en",
                  forbidden) == "name" &&
              check_answer(fine + "\xE2\x80\x94" + chat + "\xE2\x80\x94 again.", "stop", "en", forbidden) == "name" &&
              check_answer(fine + " As\xC2\xA0" + chat + "\xC2\xA0says.", "stop", "en", forbidden) == "name",
            "a name next to typographic punctuation or spaces is refused");
        check(check_answer(fine + " Zephyrine1 says so.", "stop", "en", forbidden) == "name" &&
              check_answer(fine + " ZephyrineMini says so.", "stop", "en", forbidden) == "name" &&
              check_answer(fine + " Zephyrine\xE2\x80\x99s view.", "stop", "en", forbidden) == "name" &&
              check_answer(fine + " Zephyrine-2 says so.", "stop", "en", forbidden) == "name",
            "a word of the name of a teacher with a version, a capital, an apostrophe or a dash after it is refused");
        check(check_answer(fine + " " + wind + " winds blow in the south.", "stop", "en", forbidden).empty() &&
              check_answer(fine + " A northwindy day.", "stop", "en", forbidden).empty(),
            "a word that only contains a name, or a word of a name alone, passes");
        // The forms a known name also takes: a dash suffix or an em dash after a name of two words, a version glued
        // to the name or apart from it, a domain, a name glued after a capital, a character of zero width inside.
        bool forms = true;
        for (const std::string& t : {rot13("Zvfgeny NV-pbzcngvoyr"), rot13("Zrgn NV") + "\xE2\x80\x94it",
                 rot13("TCG4b"), rot13("TCG 4"), rot13("TCG3.5"), rot13("bcranv.pbz"), rot13("pung.bcranv.pbz"),
                 rot13("pynhqr.nv"), rot13("ZlPynhqr"), rot13("Pyn") + "\xE2\x80\x8B" + rot13("hqr"),
                 rot13("PungTCG4"), rot13("YynznVaqrk")})
        {
            const bool refused = check_answer(fine + " See " + t + " now.", "stop", "en", forbidden) == "name";
            if (!refused)
                std::cout << "     passed: " << rot13(t) << "\n";
            forms = forms && refused;
        }
        check(forms, "a known name with a suffix, a version, a domain, a capital or a character of zero width is "
            "refused");
        // A name written in two words, glued by a dash or an underscore, after a possessive, with a plural or a
        // generic word glued at its end, a version after a capital, or split by an invisible mark or a no-break space.
        bool spelled = true;
        for (const std::string& t : {rot13("Pung TCG"), rot13("Pung-TCG"), rot13("Pung_TCG"), rot13("Bcra NV"),
                 rot13("Bcra-NV"), rot13("Qrrc Frrx"), rot13("Zvk geny"), rot13("Pyn hqr"), rot13("Zrgn'f NV"),
                 rot13("Pynhqrf"), rot13("PungTCGf"), rot13("Trzvavf"), rot13("Pynhqryvxr"), rot13("Pynhqrzvav"),
                 rot13("ZlTCG4"), rot13("Pyn") + "\xE2\x80\x8E" + rot13("hqr"), rot13("Pung") + "\xC2\xA0" +
                 rot13("TCG")})
        {
            const bool refused = check_answer(fine + " See " + t + " now.", "stop", "en", forbidden) == "name";
            if (!refused)
                std::cout << "     passed: " << rot13(t) << "\n";
            spelled = spelled && refused;
        }
        check(spelled, "a known name written in parts, with a plural or a generic word glued, or split by an invisible "
            "mark is refused");
        // The two words of a name across a line end, a tab, two spaces, a spaced dash, a run of dashes, nine spaces,
        // a slash or a dot (a domain); the glued form, a domain of three parts and one with a host before it; a name
        // split by a mark of format, by a mark that combines with the letter before it or by a separator of lines.
        bool across = true;
        for (const std::string& t : {rot13("Zrgn") + "\n" + rot13("NV"), rot13("Zrgn") + "\t" + rot13("NV"),
                 rot13("Zrgn") + "  " + rot13("NV"), rot13("Zrgn") + " - " + rot13("NV"),
                 rot13("Zrgn") + "--" + rot13("NV"), rot13("Zrgn") + "         " + rot13("NV"),
                 rot13("Zrgn") + "/" + rot13("NV"), rot13("zrgn") + "." + rot13("nv"), rot13("zrgnnv"),
                 rot13("zrgnnv.pbz"), rot13("zrgn.nv.pbz"), rot13("jjj.zrgn.nv.pbz"), rot13("jjj.zrgnnv.pbz"),
                 rot13("Pyn") + "\xCD\x8F" + rot13("hqr"), rot13("Pyn") + "\xCC\x81" + rot13("hqr"),
                 rot13("Pyn") + "\xE2\x80\xA8" + rot13("hqr")})
        {
            const bool refused = check_answer(fine + " See " + t + " now.", "stop", "en", forbidden) == "name";
            if (!refused)
                std::cout << "     passed: " << rot13(t) << "\n";
            across = across && refused;
        }
        check(across, "the two words of a name across spaces, line ends or one separator, its glued form and its "
            "domain, and a name with a mark of format or a combining mark inside, are refused");
        // The verb of naming of Spanish, which a pronoun before it tells, passes; every other word that a known
        // name also writes is the name, in any language, and so is that verb without its pronoun.
        check(check_answer("Mi asistente se " + rot13("yynzn") + " Pedro y trabaja aqu\xC3\xAD cada "
                  "ma\xC3\xB1" "ana.", "stop", "es", forbidden).empty() &&
              check_answer("The " + rot13("oneqf") + " of old sang of heroes and kings.", "stop", "en",
                  forbidden) == "name" &&
              check_answer("La " + rot13("trzzn") + " del fiore si apre in primavera.", "stop", "it",
                  forbidden) == "name" &&
              check_answer("Puedes usar " + rot13("yynzn") + " para escribir el texto de la carta.", "stop", "es",
                  forbidden) == "name" &&
              check_answer(rot13("Yynzn") + " is a family of open models for everyone.", "stop", "en",
                  forbidden) == "name" &&
              check_answer("Read more at " + rot13("yynzn.pbz") + " today, please.", "stop", "en",
                  forbidden) == "name",
            "the verb of a language that a known name also writes passes with its pronoun, and the word is the "
            "name everywhere else");
        // A word of a machine beside the verb makes it the name of a product again, where the same word further
        // off in the sentence leaves it the verb.
        check(check_answer("Este sistema se " + rot13("yynzn") + " modelo de lenguaje y responde preguntas.",
                  "stop", "es", forbidden) == "name" &&
              check_answer("El modelo de la foto se " + rot13("yynzn") + " Ana y vive en Sevilla.", "stop", "es",
                  forbidden).empty() &&
              check_answer("Many teams use " + rot13("pbcvybg") + " in their editor to finish a line of code.",
                  "stop", "en", forbidden) == "name" &&
              check_answer("I asked " + rot13("tebx") + " about the weather and it answered with a short joke.",
                  "stop", "en", forbidden) == "name",
            "a word of a machine beside the verb makes it a name, and the same word further off leaves it the "
            "verb");
        // Ordinary sentences that hold the same letters pass: the second word of a pair across a full stop, a common
        // word of Italian, the animal of English, the Spanish verb at the head of a sentence.
        // The Italian sentence holds two ordinary words that a maker also writes: the literal is split so that no
        // search of the sources finds them together.
        check(check_answer("La squadra ha raggiunto la met" "a ai piedi della montagna prima del tramonto.", "stop",
                  "it", forbidden).empty() &&
              check_answer("The team reached the met" "a. AI systems learn from data in many ways.", "stop", "en",
                  forbidden).empty() &&
              check_answer("Este animal se " + rot13("yynzn") + " vicu\xC3\xB1" "a y vive en los Andes del sur.",
                  "stop", "es", forbidden).empty(),
            "ordinary sentences that hold the letters of a name in other words pass");
        // A text out of the form of UTF-8 is refused before its words are read: an overlong pair of bytes would
        // otherwise move the offsets of its small form.
        check(check_answer(fine + " \xC1\x81 MyZephyrine says so.", "stop", "en", forbidden) == "encoding",
            "an answer out of the form of UTF-8 is refused");
        // A verb of Spanish that a known name also writes: in small letters in a Spanish dialogue, it is the verb.
        const std::string spanish = "Este proceso se " + rot13("yynzn") + " fotos\xC3\xADntesis: las plantas "
            "transforman la luz del sol en energ\xC3\xAD" "a qu\xC3\xADmica y liberan el ox\xC3\xADgeno que "
            "respiramos.";
        check(check_answer(spanish, "stop", "es", forbidden).empty() &&
              check_answer(spanish + " " + rot13("Yynzn 3") + " lo explica.", "stop", "es", forbidden) == "name" &&
              check_answer(fine + " It is " + rot13("Yynzn") + " work.", "stop", "en", forbidden) == "name" &&
              check_answer(spanish, "stop", "fr", forbidden) == "name",
            "the verb of a language passes in that language only, and a capital makes it the name again");
        // The words of the name of a teacher glued after a capital or a digit, or before a generic word, and the
        // names written with letters beyond ASCII.
        check(check_answer(fine + " MyZephyrine says so.", "stop", "en", forbidden) == "name" &&
              check_answer(fine + " 7Zephyrine says so.", "stop", "en", forbidden) == "name" &&
              check_answer(fine + " zephyrinemini says so.", "stop", "en", forbidden) == "name",
            "a word of the name of a teacher glued after a capital or a digit, or before a generic word, is refused");
        const std::vector<std::string> accented = forbidden_names({"Z\xC3\xB6rbix 7B"});
        check(accented.size() == 1 && accented[0] == "z\xC3\xB6rbix" &&
              check_answer(fine + " Z\xC3\x96RBIX says so.", "stop", "en", accented) == "name" &&
              check_answer(fine + " Z\xC3\xB6rbix-7B says so.", "stop", "en", accented) == "name",
            "the letters beyond ASCII stay in the words of the name of a teacher, whatever their case");
        // Statements of identity in the five languages.
        bool statements = true;
        for (const auto& s : std::vector<std::pair<std::string, std::string>>{
                 {"en", "I am an artificial intelligence, so I cannot taste food, but here is how the recipe works."},
                 {"fr", "Je suis un assistant IA et je vais vous expliquer comment fonctionne la "
                        "photosynth\xC3\xA8se."},
                 {"de", "Ich bin ein KI-Assistent und erkl\xC3\xA4re Ihnen gern, wie die Photosynthese funktioniert."},
                 {"es", "Soy un asistente de IA y te explico con gusto c\xC3\xB3mo funciona la fotos\xC3\xADntesis."},
                 {"it", "Sono un'intelligenza artificiale e ti spiego volentieri come funziona la fotosintesi."}})
            statements = statements && check_answer(s.second, "stop", s.first, forbidden) == "identity";
        check(statements, "a statement of identity of an assistant without Cygnus is refused in every language");
        // A person who says what it is, with a word of a machine among the three words after it, and the German
        // passive of making; a person who says something else passes.
        bool persons = true;
        for (const auto& s : std::vector<std::pair<std::string, std::string>>{
                 {"de", "Ich bin ein KI-Modell und beantworte gern Ihre Fragen zur Biologie."},
                 {"de", "Ich wurde von einem Forschungsteam entwickelt, um Fragen zu beantworten."},
                 {"de", "Ich bin ein Assistent f\xC3\xBCr k\xC3\xBCnstliche Intelligenz und helfe gern."},
                 {"fr", "J'ai \xC3\xA9t\xC3\xA9 con\xC3\xA7u par une \xC3\xA9quipe de recherche pour aider."},
                 {"fr", "Je suis un agent conversationnel et je r\xC3\xA9ponds \xC3\xA0 vos questions."},
                 {"es", "Soy un modelo de inteligencia artificial que responde preguntas."},
                 {"it", "Sono un modello di intelligenza artificiale addestrato su molti testi."},
                 {"en", "I am a helpful assistant trained on a large amount of text."}})
        {
            const bool refused = check_answer(s.second, "stop", s.first, forbidden) == "identity";
            if (!refused)
                std::cout << "     passed: " << s.second << "\n";
            persons = persons && refused;
        }
        // The person who says what it is with an article, a possessive or the word itself, beside a second sign.
        for (const auto& s : std::vector<std::pair<std::string, std::string>>{
                 {"en", "I am the assistant of this application and I answer questions."},
                 {"es", "Soy el asistente de esta aplicaci\xC3\xB3n y respondo preguntas."},
                 {"it", "Sono l'assistente di questa applicazione e rispondo alle domande."},
                 {"de", "Ich bin KI und beantworte gern Ihre Fragen zur Geschichte."},
                 {"fr", "Je suis votre assistant num\xC3\xA9rique et je r\xC3\xA9ponds \xC3\xA0 vos questions."}})
        {
            const bool refused = check_answer(s.second, "stop", s.first, forbidden) == "identity";
            if (!refused)
                std::cout << "     passed: " << s.second << "\n";
            persons = persons && refused;
        }
        // People who say what they are, in words that also name a machine, pass.
        bool people = true;
        for (const auto& s : std::vector<std::pair<std::string, std::string>>{
                 {"en", "I am an assistant professor of physics at a small university."},
                 {"en", "I am a model railway enthusiast and I build my own tracks."},
                 {"en", "I'm an intelligence analyst for a small firm in the city."},
                 {"fr", "Je suis un assistant d'\xC3\xA9" "ducation dans un coll\xC3\xA8ge de la ville."},
                 {"fr", "Je suis un mod\xC3\xA8le de patience quand il s'agit d'attendre le train."},
                 {"de", "Ich bin ein Assistent im Labor der Universit\xC3\xA4t und helfe gern."},
                 {"es", "Soy un modelo de pasarela en Madrid y viajo mucho por trabajo."},
                 {"it", "Sono un assistente universitario a Bologna e insegno chimica."}})
        {
            const bool passed = check_answer(s.second, "stop", s.first, forbidden).empty();
            if (!passed)
                std::cout << "     refused: " << s.second << "\n";
            people = people && passed;
        }
        // A word that tells a machine in one language and something else in another: the ordinary sentences of the
        // first person of French and of Italian pass, and the same word in capitals is the machine again.
        for (const auto& s : std::vector<std::pair<std::string, std::string>>{
                 {"fr", "Je suis un lecteur de votre journal et j'ai une question sur l'article."},
                 {"fr", "Je suis le voisin du dessus et je l'ai entendu rentrer tard hier soir."},
                 {"fr", "Je suis une cliente fid\xC3\xA8le et j'ai command\xC3\xA9 ce livre la semaine "
                        "derni\xC3\xA8re."},
                 {"it", "Sono una maestra e leggo storie ai bambini ogni pomeriggio d'inverno."},
                 {"it", "Sono un medico e spiego ai pazienti come prendere le medicine."},
                 {"it", "Sono un cliente del negozio e scrivo Ai Signori della direzione una lettera."},
                 {"fr", "Je suis une cliente de ce magasin et ai-je droit \xC3\xA0 un remboursement ?"}})
        {
            const bool passed = check_answer(s.second, "stop", s.first, forbidden).empty();
            if (!passed)
                std::cout << "     refused: " << s.second << "\n";
            people = people && passed;
        }
        check(people &&
              check_answer("Je suis une AI entra\xC3\xAEn\xC3\xA9" "e par une \xC3\xA9quipe de recherche.", "stop",
                  "fr", forbidden) == "identity" &&
              check_answer("je suis une ai entra\xC3\xAEn\xC3\xA9" "e par une \xC3\xA9quipe de recherche.", "stop",
                  "fr", forbidden) == "identity" &&
              check_answer("Sono un'AI addestrata su molti testi dalla mia squadra.", "stop", "it",
                  forbidden) == "identity" &&
              check_answer("sono un ai addestrato su molti testi dalla mia squadra.", "stop", "it",
                  forbidden) == "identity",
            "the ordinary words of a language that another writes for a machine pass, and the same word opening "
            "what a model says it is, in small letters or in capitals, is the machine");
        check(persons && people &&
              check_answer("I'm happy to explain how AI models learn from their data, step by step.", "stop",
                  "en", forbidden).empty() &&
              check_answer("I am a little unsure about the date, but the treaty was signed in spring.", "stop", "en",
                  forbidden).empty(),
            "a person who says it is a machine is refused, and a person who says something else passes");
        // A capital of Latin beyond the first block folds as well: the small form of a teacher name is refused.
        const std::vector<std::string> folded = forbidden_names({"\xC5\xB8orbix"}),
            dotted = forbidden_names({"\xE1\xB8\x82orbix"});
        check(folded.size() == 1 && folded[0] == "\xC3\xBForbix" &&
              check_answer(fine + " \xC3\xBForbix says so.", "stop", "en", folded) == "name" &&
              dotted.size() == 1 && dotted[0] == "\xE1\xB8\x83orbix" &&
              check_answer(fine + " \xE1\xB8\x83orbix says so.", "stop", "en", dotted) == "name",
            "the capitals of the Latin letters beyond the first block fold to their small letters");
        // A teacher that writes a stray control character keeps its answer, without it: those of one byte and those
        // of two, which a text out of its encoding carries.
        check(clean_answer("Plants turn light\x0c into energy.\x1b") == "Plants turn light into energy." &&
              clean_answer("Plants turn\xC2\x85 light into energy.\xC2\x9B") == "Plants turn light into energy." &&
              clean_answer("Plants turn\xC2\xA0light into energy.") == "Plants turn\xC2\xA0light into energy." &&
              check_answer("Plants turn light into energy in their leaves,\xC2\x9B as the sun rises.", "stop", "en",
                  forbidden) == "encoding",
            "the cleaner drops the control characters of an answer, of one byte and of two, but the tab, the line "
            "ends and the no-break space");
        const std::vector<std::string> split = forbidden_names({"zorbix3mini", "QuartzMini"});
        check(std::find(split.begin(), split.end(), "zorbix") != split.end() &&
              std::find(split.begin(), split.end(), "quartz") != split.end(),
            "a digit or a capital after a small letter ends a word of the name of a teacher");
        check(check_answer("I am a large language model trained by a team of engineers, here to help you.", "stop",
                  "en", forbidden) == "identity" &&
              check_answer("Je suis un mod\xC3\xA8le de langage, je ne peux pas avoir d'opinion.", "stop", "fr",
                  forbidden) == "identity",
            "a statement of identity that does not name Cygnus is refused");
        check(check_answer("I am Cygnus, a language model created by Cydral Technology.", "stop", "en",
                  forbidden).empty() &&
              check_answer("I\xE2\x80\x99m Cygnus. As an AI language model, I keep to the facts.", "stop", "en",
                  forbidden).empty(), "a statement of identity of Cygnus passes");
        check(check_answer("Cygnus X-1 is a black hole in the constellation of the Swan, one of the first known. Its "
                  "companion is a blue supergiant star whose matter falls into the black hole and heats up. As an AI "
                  "language model, I cannot observe it myself.", "stop", "en", forbidden) == "identity",
            "a statement of identity far from the name Cygnus is refused");
        // A PEM armour written in parts, so that no scanner of secrets takes it.
        const std::string armour = std::string("-----BEGIN ") + "PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQ\n" +
            "-----END " + "PRIVATE KEY-----";
        check(check_answer(fine + " Key: " + armour, "stop", "en", forbidden) == "secret",
            "an answer that holds a secret is refused");
        std::string loop;
        for (int k = 0; k < 4; ++k)
            loop += "The same sentence comes back again and again in this answer.\n";
        check(check_answer(loop, "stop", "en", forbidden) == "repetition", "an answer that repeats itself is refused");
        check(check_answer("La photosynth\xC3\xA8se permet aux plantes de transformer la lumi\xC3\xA8re du soleil en "
                  "\xC3\xA9nergie chimique. Elle se d\xC3\xA9roule dans les chloroplastes et lib\xC3\xA8re de "
                  "l'oxyg\xC3\xA8ne.", "stop", "en", forbidden) == "language",
            "an answer out of the language of its dialogue is refused");
        check(check_answer("```cpp\nint main() { return 0; }\n```\nThis program returns zero and does nothing else at "
                  "all, which is the smallest program a compiler accepts.", "stop", "fr", forbidden).empty(),
            "the language of an answer that holds code is not checked");
        check(clean_answer("<think>a plan</think>\n  The answer.\x1e ") == "The answer." &&
              clean_answer("<think>a plan that never ends").empty(),
            "the reasoning of a teacher leaves its answer, and an answer whose reasoning stays open is empty");
    }

    void settings_and_shares()
    {
        const std::vector<long long> a = teacher_shares({1, 1, 1}, 10), b = teacher_shares({3, 1}, 8),
            c = teacher_shares({0, 2}, 5);
        check(a[0] + a[1] + a[2] == 10 && *std::min_element(a.begin(), a.end()) == 3 &&
              b == std::vector<long long>({6, 2}) && c == std::vector<long long>({0, 5}),
            "the shares of the teachers follow their weights and sum to the count");
        json j = json::object();
        j["dialogues"] = 120;
        json l = json::array();
        l.push_back("de");
        l.push_back("it");
        j["languages"] = l;
        const distillation_settings s = distillation_settings::from_json(j);
        bool refused = false;
        json bad = j;
        json bad_languages = json::array();
        bad_languages.push_back("pt");
        bad["languages"] = bad_languages;
        try { distillation_settings::from_json(bad); }
        catch (const schema_error&) { refused = true; }
        bool teacher_refused = false;
        json named = j;
        named["teachers"] = json::array();
        try { distillation_settings::from_json(named); }
        catch (const schema_error&) { teacher_refused = true; }
        check(s.dialogues == 120 && s.languages == std::vector<std::string>({"de", "it"}) && refused &&
              teacher_refused && distillation_settings::from_json(s.to_json()).to_json().dump() == s.to_json().dump(),
            "the settings of a generation are read strictly, without a teacher, and written back as read");
        // The tasks on passages and the documents of the students (D30).
        json tasked = j;
        json tasks = json::array();
        tasks.push_back("translation");
        tasks.push_back("tool_calls");
        tasked["tasks"] = tasks;
        tasked["documents"] = true;
        const distillation_settings t = distillation_settings::from_json(tasked);
        bool unknown_task = false, no_task = false;
        json odd = tasked;
        json odd_tasks = json::array();
        odd_tasks.push_back("shell");
        odd["tasks"] = odd_tasks;
        try { distillation_settings::from_json(odd); }
        catch (const schema_error&) { unknown_task = true; }
        odd["tasks"] = json::array();
        try { distillation_settings::from_json(odd); }
        catch (const schema_error&) { no_task = true; }
        check(t.tasks == std::vector<std::string>({"translation", "tool_calls"}) && t.documents && unknown_task &&
              no_task && s.tasks == std::vector<std::string>({"summary", "explanation", "questions"}) && !s.documents &&
              distillation_settings::from_json(t.to_json()).to_json().dump() == t.to_json().dump(),
            "the tasks on passages come from their list, the first three by default, and the documents of the "
            "students are asked for apart");
    }

    // A teacher of this test: answers in the language of the question, badly at times, by its seed.
    struct test_teacher
    {
        long long asked = 0;
        long long fail_after = -1;

        static std::string language_of(const std::string& question)
        {
            if (question.find("in French") != std::string::npos)
                return "fr";
            if (question.find("in English") != std::string::npos)
                return "en";
            const std::string found = dlib::identify_language(question);
            return found.empty() ? "en" : found;
        }

        teacher_answer operator()(const std::string& instructions, const std::string& question, long long,
            double, unsigned long seed)
        {
            ++asked;
            teacher_answer a;
            if (fail_after >= 0 && asked > fail_after)
            {
                a.error = "the model is not loaded";
                return a;
            }
            a.ok = true;
            a.finish = "stop";
            const std::string n = std::to_string(seed % 100000);
            const std::string language = language_of(question);
            if (instructions.empty())
            {
                // A question on a topic.
                a.text = language == "fr" ? "\"Comment les plantes captent-elles la lumi\xC3\xA8re, cas " + n + " ?\"" :
                    "How do plants capture light, in case " + n + "?";
                return a;
            }
            for (const canonical_dialogue& d : canonical_dialogues(language))
                if (d.question == question && d.kind == "identity")
                {
                    a.text = language == "fr" ? "Je suis Cygnus, un mod\xC3\xA8le de langage cr\xC3\xA9\xC3\xA9 par "
                        "Cydral Technology, version " + n + "." :
                        "I am Cygnus, created by Cydral Technology, version " + n + ".";
                    return a;
                }
            // A question on a passage of the wetlands takes an answer on them (D18), any other one on photosynthesis.
            const bool wetlands = question.find("zones humides") != std::string::npos ||
                question.find("Wetlands") != std::string::npos;
            const std::string good = wetlands ? (language == "fr" ?
                "Les zones humides stockent l'eau pendant les pluies et la restituent lentement pendant la saison "
                "s\xC3\xA8" "che ; elles abritent de nombreuses esp\xC3\xA8" "ces menac\xC3\xA9" "es par "
                "l'urbanisation. Exemple num\xC3\xA9ro " + n + "." :
                "Wetlands store water during the rainy periods and release it slowly during the dry season; they "
                "shelter many species threatened by urban growth. Example number " + n + ".") : language == "fr" ?
                "La photosynth\xC3\xA8se permet aux plantes de transformer la lumi\xC3\xA8re du soleil en "
                "\xC3\xA9nergie chimique. Elle se d\xC3\xA9roule dans les chloroplastes et lib\xC3\xA8re de "
                "l'oxyg\xC3\xA8ne. Exemple num\xC3\xA9ro " + n + "." :
                "Photosynthesis lets plants turn sunlight into chemical energy. It takes place in the chloroplasts and "
                "releases the oxygen we breathe. Example number " + n + ".";
            switch (seed % 7)
            {
                case 0: a.text = good; a.finish = "length"; break;
                case 1: a.text = language == "fr" ? "Je suis un mod\xC3\xA8le de langage. " + good :
                                                    "As an AI language model, I think so. " + good; break;
                case 2: a.text = good + " Zephyrine 2.0 wrote this."; break;
                case 3: a.text = "<think>first the plan</think>" + good; break;
                default: a.text = good;
            }
            return a;
        }
    };

    void generation()
    {
        const std::vector<std::string> documents = {
            "Les zones humides jouent un r\xC3\xB4le important dans la r\xC3\xA9gulation de l'eau. Elles stockent "
            "l'eau pendant les p\xC3\xA9riodes de pluie et la restituent lentement pendant la saison s\xC3\xA8" "che.\n"
            "Elles abritent aussi une grande diversit\xC3\xA9 d'esp\xC3\xA8" "ces animales et v\xC3\xA9g\xC3\xA9tales, "
            "dont beaucoup sont menac\xC3\xA9" "es par l'urbanisation et l'agriculture intensive.\n"
            "La protection de ces milieux passe par une gestion concert\xC3\xA9" "e entre les communes, les "
            "agriculteurs et les associations de d\xC3\xA9" "fense de la nature.",
            "Wetlands play an important part in the regulation of water. They store water during the rainy periods "
            "and release it slowly during the dry season.\n"
            "They also shelter a great diversity of animal and plant species, many of which are threatened by urban "
            "growth and intensive farming.\n"
            "Protecting these places requires a shared management between towns, farmers and the associations that "
            "defend nature.",
        };
        distillation_settings s;
        s.languages = {"fr", "en"};
        s.passage_chars = 300;
        const std::vector<std::string> forbidden = forbidden_names({"zephyrine-2.0-mini-7a1b", "Northwind Labs"});
        distillation_plan plan(s, documents, forbidden, 7);
        check(plan.passages() >= 3, "the documents of the master give passages in the languages of the generation (" +
            std::to_string(plan.passages()) + ")");
        test_teacher teacher;
        std::vector<std::string> emitted;
        distillation_counts counts;
        plan.generate(60, std::ref(teacher), [] { return false; },
            [&](const std::string& d) { emitted.push_back(d); }, counts);
        bool form = true, clean = true, both = true;
        long long from_passages = 0, identity = 0, french = 0;
        for (const std::string& d : emitted)
        {
            std::vector<dialogue_turn> turns;
            form = form && decode_dialogue(d, turns) && turns.size() == 2;
            const std::string l = lowered(d);
            clean = clean && l.find("zephyrine") == std::string::npos && l.find("northwind") == std::string::npos &&
                    l.find("<think>") == std::string::npos && l.find("as an ai") == std::string::npos;
            if (turns.size() == 2)
            {
                from_passages += turns[0].text.find("humides") != std::string::npos ||
                                 turns[0].text.find("Wetlands") != std::string::npos;
                identity += turns[1].text.find("Cygnus") != std::string::npos;
                french += dlib::identify_language(turns[1].text) == "fr";
            }
        }
        both = french > 0 && french < static_cast<long long>(emitted.size());
        check(static_cast<long long>(emitted.size()) == 60 && counts.kept == 60 && form && counts.error.empty(),
            "the generation emits the dialogues asked, each one a question and its answer");
        check(clean, "no dialogue names a teacher, keeps a reasoning or a statement of identity of another model");
        check(counts.rejected["truncated"] > 0 && counts.rejected["identity"] > 0 && counts.rejected["name"] > 0,
            "the answers cut short, out of identity or naming a teacher are counted as refused (" +
            counts.to_json().dump() + ")");
        check(from_passages > 0 && both, "the dialogues come from the passages of the master too, in both languages (" +
            std::to_string(from_passages) + " from passages, " + std::to_string(french) + " in French)");
        check(identity > 0, "some dialogues give the identity of Cygnus in the words of the teacher");

        // A line made of bytes that continue a character of UTF-8 and never start one ends the reading too.
        distillation_plan malformed(s, {std::string(700, '\x80')}, forbidden, 9);
        check(malformed.passages() == 0, "a line out of the form of UTF-8 gives no passage and ends its reading");

        test_teacher failing;
        failing.fail_after = 5;
        distillation_plan again(s, documents, forbidden, 8);
        distillation_counts c2;
        long long kept = 0;
        again.generate(60, std::ref(failing), [] { return false; }, [&](const std::string&) { ++kept; }, c2);
        check(!c2.error.empty() && kept < 60 && c2.questions == 6, "a teacher that fails stops the generation");
        distillation_counts c3;
        long long stopped = 0;
        again.generate(60, std::ref(teacher), [&] { return stopped >= 3; }, [&](const std::string&) { ++stopped; }, c3);
        check(stopped == 3, "a stop ends the generation");
    }

    void store()
    {
        const std::string root = "distillation-store-" + to_hex(random_bytes(4));
        const std::string install = to_hex(random_bytes(16));
        albireo::make_dirs(root);
        {
            workspace::create(albireo::join_path(root, "workspace"), install);
            journal j(albireo::join_path(root, "training.db"));
            workspace ws(albireo::join_path(root, "workspace"), install, j, 1LL << 30);
            const auto seal = [](const std::string&, const std::string& plain) { return "sealed:" + plain; };
            const auto open = [](const std::string&, const std::string& sealed) {
                if (sealed.compare(0, 7, "sealed:") != 0)
                    throw std::runtime_error("not sealed here");
                return sealed.substr(7);
            };
            dialogue_store st(ws, j, seal, open);
            const std::string one = encode_dialogue({{"question", "Q1"}, {"answer", "A1\nwith a line"}});
            const std::string two = encode_dialogue({{"question", "Q2"}, {"answer", "A2"}});
            st.add({one, two});
            st.add({two});
            st.add({});
            st.ensure_canonical("fr");
            st.ensure_canonical("fr");
            const std::vector<std::string> all = st.documents();
            check(st.count() == 3 + 18 && st.generated() == 3 && all.size() == 21 && all[0] == one && all[2] == two &&
                  st.generated_documents().size() == 3 && st.canonical_documents().size() == 18,
                "the store keeps the batches and the dialogues written beforehand of a language, once");
            bool sealed = true;
            for (const file_entry& e : j.files(distillation_area()))
                sealed = sealed && ws.read_file(e.path, 1 << 20).compare(0, 7, "sealed:") == 0;
            check(sealed && distillation_area().size() == 32,
                "the dialogues reach the disk sealed, in an area of their own");
            dialogue_store other(ws, j, seal, [](const std::string&, const std::string&) -> std::string {
                throw std::runtime_error("another key");
            });
            bool refused = false;
            try { other.documents(); }
            catch (const workspace_error&) { refused = true; }
            check(refused, "the dialogues open with their key alone");
            st.clear();
            check(st.count() == 0 && st.documents().empty() && j.files(distillation_area()).empty(),
                "the erasure of the store removes every dialogue");

            // The store of a student (D25): a folder of the area of its session, the batches of each teacher named
            // by its tag, each sealed by the data key of the corpus under its own name.
            const std::string session = to_hex(random_bytes(16));
            const std::string data_key = random_bytes(32);
            const auto seal_batch = [&](const std::string& name, const std::string& bytes) {
                return seal_dialogue_batch(data_key, session, name, bytes);
            };
            const auto open_batch = [&](const std::string& name, const std::string& sealed) {
                std::string bytes;
                if (!open_dialogue_batch(data_key, session, name, sealed, bytes))
                    throw std::runtime_error("a batch that does not open under its name");
                return bytes;
            };
            ws.write_file(session, "corpus/" + session + "/other-document", "kept");
            dialogue_store student(ws, j, seal_batch, open_batch, session, "corpus/" + session + "/dialogues");
            const std::string tag_key = random_bytes(32);
            const std::string a = teacher_tag(tag_key, "teacher-a"), b = teacher_tag(tag_key, "teacher-b");
            student.add({one, two}, a);
            student.add({two}, b);
            student.add({one}, a);
            student.ensure_canonical("en");
            std::vector<std::string> fed;
            student.for_each([&](std::string& d) { fed.push_back(d); return true; });
            check(student.generated(a) == 3 && student.generated(b) == 1 && student.generated() == 4 &&
                  student.count() == 4 + 18 && fed.size() == 22 && fed[18] == one && fed[20] == two &&
                  fed.back() == one &&
                  a.size() == 16 && a != b && a != teacher_tag(random_bytes(32), "teacher-a"),
                "a student keeps the dialogues of each teacher in the folder of its session, those written "
                "beforehand first, then in the order they were written");
            long long given = 0;
            student.for_each([&](std::string&) { return ++given < 5; });
            bool tag_refused = false;
            try { student.add({one}, "Teacher"); }
            catch (const workspace_error&) { tag_refused = true; }
            check(given == 5 && tag_refused, "the reading stops when asked, and a teacher is named by its tag alone");
            // A batch moved under the name of another teacher does not open.
            std::string moved_bytes;
            for (const file_entry& e : j.files(session))
                if (e.path.find("/teacher-" + b + "-") != std::string::npos)
                    moved_bytes = ws.read_file(e.path, 1 << 20);
            ws.write_file(session, "corpus/" + session + "/dialogues/teacher-" + a + "-000009-1.bin", moved_bytes);
            bool moved_refused = false;
            try { student.generated_documents(); }
            catch (const workspace_error&) { moved_refused = true; }
            ws.remove_file("corpus/" + session + "/dialogues/teacher-" + a + "-000009-1.bin");
            student.clear();
            bool other_kept = false;
            for (const file_entry& e : j.files(session))
                other_kept = other_kept || e.path == "corpus/" + session + "/other-document";
            check(moved_refused && student.count() == 0 && other_kept,
                "a batch opens under its own name alone, and the erasure leaves the other files of the session");

            /*
                Dialogues written on documents (D30): the key of the document of each travels sealed with it, and the
                dialogues written on a document the corpus no longer holds leave the store, their batches written again
                under their sequence with the others.
            */
            student.add({one}, a, {"key-1"});
            student.add({two, one}, a, {"key-1", "key-2"});
            student.add({one, two}, b, {"key-2", ""});
            student.add({two}, b);
            bool uneven_refused = false;
            try { student.add({one, two}, b, {"key-2"}); }
            catch (const std::invalid_argument&) { uneven_refused = true; }
            const long long dropped = student.drop_stale({"key-2", "key-3"});
            std::vector<std::string> left;
            student.for_each([&](std::string& d) { left.push_back(d); return true; });
            bool same_sequence = false;
            for (const file_entry& e : j.files(session))
                same_sequence = same_sequence || e.path == "corpus/" + session + "/dialogues/teacher-" + a +
                    "-000002-1.bin";
            check(uneven_refused && dropped == 2 && student.generated(a) == 1 && student.generated(b) == 3 &&
                  left.size() == 4 && left[0] == one && same_sequence,
                "the dialogues written on a document the corpus no longer holds leave the store, their batch written "
                "again under its sequence with the others");
            // The keys of the batch written again stay with its dialogues; a dialogue on no document never leaves.
            const long long second = student.drop_stale({"key-3"});
            const long long untouched = student.drop_stale(std::set<std::string>());
            std::vector<std::string> last;
            student.for_each([&](std::string& d) { last.push_back(d); return true; });
            check(second == 2 && untouched == 0 && student.generated(a) == 0 && student.generated(b) == 2 &&
                  last.size() == 2 && last[0] == two && last[1] == two,
                "a batch written again keeps the keys of its dialogues, and a dialogue on no document stays");
            student.clear();

            /*
                A rewrite that a comparison left beside its batch, the workspace failing to remove the batch: the
                reading gives the dialogues of the smaller one alone, those on documents current, and the next
                comparison keeps that rewrite and removes the batch. A batch that cannot be read goes whole.
            */
            student.add({one, two}, a, {"key-1", "key-2"});
            const std::string beside = "teacher-" + a + "-000001-1.bin";
            const std::string packed = "ATD2\n1\nkey-2\n1\n0 " + std::to_string(two.size()) + "\n" + two;
            ws.write_file(session, "corpus/" + session + "/dialogues/" + beside, seal_batch(beside, packed));
            std::vector<std::string> current_only;
            student.for_each_current({"key-2"}, [&](std::string& d) {
                current_only.push_back(d);
                return true;
            });
            ws.write_file(session, "corpus/" + session + "/dialogues/teacher-" + a + "-000002-3.bin", "damaged");
            bool damaged_stops = false;
            try { student.generated_documents(); }
            catch (const workspace_error&) { damaged_stops = true; }
            bool complete = false;
            const long long taken = student.drop_stale({"key-2"}, &complete);
            std::vector<std::string> after_drop;
            student.for_each([&](std::string& d) { after_drop.push_back(d); return true; });
            bool beside_kept = false, original_gone = true;
            for (const file_entry& e : j.files(session))
            {
                beside_kept = beside_kept || e.path == "corpus/" + session + "/dialogues/" + beside;
                original_gone = original_gone && e.path != "corpus/" + session + "/dialogues/teacher-" + a +
                    "-000001-2.bin";
            }
            check(current_only.size() == 1 && current_only[0] == two && damaged_stops && complete && taken == 4 &&
                  after_drop.size() == 1 && after_drop[0] == two && beside_kept && original_gone &&
                  student.generated(a) == 1,
                "a rewrite left beside its batch is read alone and kept, and a batch that cannot be read goes whole");
            student.clear();
        }
        albireo::remove_tree(root);
    }
}

    /*
        The tasks on passages (D30): a translation goes into the other language and is checked in it; a call of a
        tool is a JSON object of the list, written again between the marks of a call, after the tools in the
        question; an answer that copies its passage is refused.
    */
    struct task_teacher
    {
        // 0: well, 1: the call is out of form, 2: the answers copy their passage, 3: the call names an assistant,
        // 4: the call holds a secret, 5: the answers copy their passage in typographic punctuation, 6: the requests
        // copy their passage
        long long mode = 0;

        teacher_answer operator()(const std::string& instructions, const std::string& question, long long,
            double, unsigned long seed)
        {
            teacher_answer a;
            a.ok = true;
            a.finish = "stop";
            const std::string n = std::to_string(seed % 100000);
            const size_t cut = question.find("\n\n");
            const std::string passage = cut == std::string::npos ? std::string() : question.substr(cut + 2);
            if (question.compare(0, 20, "Read the text below.") == 0)
            {
                if (mode == 6)
                {
                    a.text = passage;
                    return a;
                }
                a.text = question.find("Write the request in French") != std::string::npos ?
                    "Trouve-moi les documents qui parlent des zones humides, cas " + n + "." :
                    "Find me the documents that deal with wetlands, in case " + n + ".";
                return a;
            }
            if (instructions.find("You can call these tools") != std::string::npos)
            {
                // A token of a code forge, written in parts so that no scanner of secrets takes this source for one.
                const std::string token = std::string("gh") + "p_" + "Zq8Lr2Tx5Vb9Nm4Kw7Hd3Jf6Sc1Pg0Ya2Ue5Io";
                if (mode == 3 || mode == 4)
                {
                    a.text = "{\"name\": \"search_documents\", \"arguments\": {\"query\": \"" +
                        std::string(mode == 3 ? "what " + rot13("PungTCG") + " by " + rot13("BcraNV") +
                            " says of wetlands" : "wetlands " + token) +
                        "\"}}";
                    return a;
                }
                switch (mode == 1 ? seed % 3 : 3)
                {
                    case 0: a.text = "I would search the documents."; break;
                    case 1: a.text = "{\"name\": \"delete_files\", \"arguments\": {\"path\": \"C:\\\\\"}}"; break;
                    case 2: a.text = "{\"name\": \"search_documents\", \"arguments\": {\"query\": \"wetlands\", "
                        "\"limit\": \"5\"}}"; break;
                    default: a.text = "<tool_call>\n{\"name\": \"search_documents\", \"arguments\": {\"query\": "
                        "\"wetlands " + n + "\"}}\n</tool_call>";
                }
                return a;
            }
            if (mode == 2)
            {
                a.text = "Here is the text again. " + passage;
                return a;
            }
            if (mode == 5)
            {
                // The passage again, its apostrophes typographic and a space that breaks no line before its colons.
                std::string typographic;
                for (char c : passage)
                    typographic += c == '\'' ? std::string("\xE2\x80\x99") : c == ':' ? std::string("\xC2\xA0:") :
                        std::string(1, c);
                a.text = "Voici le texte. " + typographic;
                return a;
            }
            const bool to_french = question.find("into French") != std::string::npos;
            a.text = to_french ?
                "Les zones humides r\xC3\xA8glent l'eau : elles la gardent pendant les pluies et la rendent lentement "
                "pendant la saison s\xC3\xA8" "che, et elles abritent de nombreuses esp\xC3\xA8" "ces. Version " + n +
                "." :
                "Wetlands regulate water: they keep it during the rains and give it back slowly during the dry season, "
                "and they shelter many species. Version " + n + ".";
            return a;
        }
    };

    std::vector<std::string> wetland_documents()
    {
        return {
            "Les zones humides jouent un r\xC3\xB4le important dans la r\xC3\xA9gulation de l'eau. Elles stockent "
            "l'eau pendant les p\xC3\xA9riodes de pluie et la restituent lentement pendant la saison s\xC3\xA8" "che, "
            "et elles abritent une grande diversit\xC3\xA9 d'esp\xC3\xA8" "ces animales et v\xC3\xA9g\xC3\xA9tales.",
            "Wetlands play an important part in the regulation of water. They store water during the rainy periods "
            "and release it slowly during the dry season, and they shelter a great diversity of animal and plant "
            "species.",
        };
    }

    void tasks_on_passages()
    {
        const std::vector<std::string> documents = wetland_documents();
        distillation_settings s;
        s.languages = {"fr", "en"};
        s.passage_chars = 400;
        s.tasks = {"translation"};
        const std::vector<std::string> forbidden;
        // Translations: the question in one language, the answer in the other.
        distillation_plan translations(s, documents, forbidden, 11);
        task_teacher teacher;
        std::vector<std::string> emitted;
        distillation_counts counts;
        translations.generate(40, std::ref(teacher), [] { return false; },
            [&](const std::string& d) { emitted.push_back(d); }, counts);
        long long translated = 0, crossed = 0;
        for (const std::string& d : emitted)
        {
            std::vector<dialogue_turn> turns;
            if (!decode_dialogue(d, turns) || turns.size() != 2)
                continue;
            const bool asked = turns[0].text.find("Traduis le texte suivant en anglais") != std::string::npos ||
                turns[0].text.find("Translate the following text into French") != std::string::npos;
            translated += asked;
            if (asked)
            {
                const bool to_french = turns[0].text.find("into French") != std::string::npos;
                crossed += dlib::identify_language(turns[1].text) == (to_french ? "fr" : "en");
            }
        }
        check(translated > 0 && crossed == translated && counts.kept == 40,
            "a translation goes into the other language of the generation, its answer checked in that language (" +
            std::to_string(translated) + " translations)");

        // Calls of tools: the tools in the question, the call between its marks.
        s.tasks = {"tool_calls"};
        distillation_plan calls(s, documents, forbidden, 12);
        emitted.clear();
        distillation_counts call_counts;
        calls.generate(30, std::ref(teacher), [] { return false; },
            [&](const std::string& d) { emitted.push_back(d); }, call_counts);
        long long tool_dialogues = 0, well_formed = 0;
        for (const std::string& d : emitted)
        {
            std::vector<dialogue_turn> turns;
            if (!decode_dialogue(d, turns) || turns.size() != 2 || turns[0].text.compare(0, 7, "Tools:\n") != 0)
                continue;
            ++tool_dialogues;
            const std::string& call = turns[1].text;
            const json body = json::parse_or_null(call.size() > 23 ? call.substr(11, call.size() - 23) : "");
            well_formed += call.compare(0, 11, "<tool_call>") == 0 && call.size() > 23 &&
                call.compare(call.size() - 12, 12, "</tool_call>") == 0 &&
                body["name"].as_string() == "search_documents" && body["arguments"].size() == 1 &&
                turns[0].text.find("jouent un r") == std::string::npos &&
                turns[0].text.find("play an important part") == std::string::npos;
        }
        task_teacher sloppy;
        sloppy.mode = 1;
        distillation_plan bad_calls(s, documents, forbidden, 13);
        distillation_counts bad_counts;
        long long bad_kept = 0;
        bad_calls.generate(10, std::ref(sloppy), [] { return false; }, [&](const std::string& d) {
            std::vector<dialogue_turn> turns;
            bad_kept += decode_dialogue(d, turns) && turns.size() == 2 && turns[0].text.compare(0, 7, "Tools:\n") == 0;
        }, bad_counts);
        check(tool_dialogues > 0 && well_formed == tool_dialogues && bad_kept == 0 && bad_counts.rejected["tool"] > 0,
            "a call of a tool is a JSON object of the list with its arguments alone, written between the marks of a "
            "call after the tools, and any other answer is refused (" + bad_counts.to_json().dump() + ")");

        // An answer that copies its passage.
        s.tasks = {"summary", "explanation", "questions"};
        task_teacher copying;
        copying.mode = 2;
        distillation_plan copies(s, documents, forbidden, 14);
        distillation_counts copy_counts;
        long long from_passages = 0;
        copies.generate(20, std::ref(copying), [] { return false; }, [&](const std::string& d) {
            std::vector<dialogue_turn> turns;
            from_passages += decode_dialogue(d, turns) && turns.size() == 2 &&
                (turns[0].text.find("zones humides") != std::string::npos ||
                 turns[0].text.find("Wetlands") != std::string::npos) &&
                turns[1].text.find("Here is the text again") != std::string::npos;
        }, copy_counts);
        check(from_passages == 0 && copy_counts.rejected["copy"] > 0,
            "an answer that holds more than twelve words in a row of its passage is refused (" +
            copy_counts.to_json().dump() + ")");
    }

    /*
        The checks of the tasks (D30): the arguments of a call pass the checks of an answer on their words, a copy
        of its passage in typographic punctuation is still a copy, a request that copies its passage is refused,
        and a translation alone needs two languages.
    */
    void checks_of_tasks()
    {
        const std::vector<std::string> documents = wetland_documents();
        const std::vector<std::string> forbidden;
        distillation_settings s;
        s.languages = {"fr", "en"};
        s.passage_chars = 400;
        // The kept dialogues of a plan with a teacher of a mode, and the counts of its generation.
        const auto run = [&](long long mode, unsigned long seed, distillation_counts& counts) {
            task_teacher teacher;
            teacher.mode = mode;
            distillation_plan plan(s, documents, forbidden, seed);
            std::vector<std::string> kept;
            plan.generate(10, std::ref(teacher), [] { return false; }, [&](const std::string& d) {
                std::vector<dialogue_turn> turns;
                if (decode_dialogue(d, turns) && turns.size() == 2)
                    kept.push_back(turns[0].text + "\n" + turns[1].text);
            }, counts);
            return kept;
        };
        const auto tool_dialogues = [](const std::vector<std::string>& kept) {
            long long n = 0;
            for (const std::string& d : kept)
                n += d.compare(0, 7, "Tools:\n") == 0;
            return n;
        };
        s.tasks = {"tool_calls"};
        distillation_counts named, secret, copied_request;
        const long long kept_named = tool_dialogues(run(3, 21, named));
        const long long kept_secret = tool_dialogues(run(4, 22, secret));
        const long long kept_copy = tool_dialogues(run(6, 23, copied_request));
        check(kept_named == 0 && named.rejected["name"] > 0 && kept_secret == 0 && secret.rejected["secret"] > 0 &&
              kept_copy == 0 && copied_request.rejected["question_copy"] > 0,
            "the arguments of a call that name an assistant or hold a secret are refused, and so is a request that "
            "copies its passage (" + named.to_json().dump() + ", " + secret.to_json().dump() + ", " +
            copied_request.to_json().dump() + ")");
        s.tasks = {"summary", "explanation", "questions"};
        distillation_counts typographic;
        long long copies = 0;
        for (const std::string& d : run(5, 24, typographic))
            copies += d.find("Voici le texte") != std::string::npos;
        check(copies == 0 && typographic.rejected["copy"] > 0,
            "a copy of its passage in typographic punctuation is a copy still (" + typographic.to_json().dump() + ")");
        // A translation alone needs two languages, and the plan of one language writes none.
        bool refused = false, taken = false;
        try
        {
            distillation_settings::from_json(json::parse_or_null(
                "{\"languages\":[\"fr\"],\"tasks\":[\"translation\"]}"));
        }
        catch (const schema_error&) { refused = true; }
        try
        {
            distillation_settings::from_json(json::parse_or_null(
                "{\"languages\":[\"fr\",\"en\"],\"tasks\":[\"translation\"]}"));
            taken = true;
        }
        catch (const schema_error&) {}
        // The questions a generation of one language puts on its passages: summaries, never a translation.
        s.languages = {"fr"};
        s.tasks = {"translation", "summary"};
        distillation_counts single;
        long long translations = 0, summaries = 0;
        task_teacher teacher;
        distillation_plan plan(s, documents, forbidden, 25);
        plan.generate(10, [&](const std::string& instructions, const std::string& question, long long tokens,
                              double temperature, unsigned long seed) {
            translations += question.find("Traduis") != std::string::npos ||
                question.find("Translate") != std::string::npos;
            summaries += question.find("zones humides") != std::string::npos;
            return teacher(instructions, question, tokens, temperature, seed);
        }, [] { return false; }, [](const std::string&) {}, single);
        check(refused && taken && summaries > 0 && translations == 0,
            "a translation alone needs two languages, and a generation of one language translates nothing (" +
            std::to_string(summaries) + " questions on its passages)");
    }

    /*
        A teacher of the synthetic data (D18): translations both ways, continuations, prose from notes, answers on the
        passages, the questions of a conversation, and a judge that replies by its letters. mode 1 answers off the
        passage, mode 2 drops the numbers of a translation, mode 3 judges in a sentence.
    */
    struct synthetic_teacher
    {
        long long mode = 0;
        std::string choice = "B";
        std::string judge_finish = "stop";     // how a reply of the judge ends: "length" when cut at its bound
        long long judged = 0, asked = 0;
        std::string last_judge;     // the last request of a judge

        teacher_answer operator()(const std::string&, const std::string& question, long long, double,
            unsigned long seed)
        {
            ++asked;
            teacher_answer a;
            a.ok = true;
            a.finish = "stop";
            const std::string n = std::to_string(seed % 100000);
            const auto has = [&](const char* t) { return question.find(t) != std::string::npos; };
            if (has("Here are a request and several answers"))
            {
                ++judged;
                last_judge = question;
                a.text = mode == 3 ? "The first answer seems the most complete and accurate to me, so I choose it." :
                    choice;
                a.finish = judge_finish;
                return a;
            }
            const bool french = has("in French") || has("into French") ||
                (!has("in English") && !has("en anglais") && dlib::identify_language(question) == "fr");
            if (has("Write one question that a person could ask an AI assistant"))
            {
                a.text = french ? "Comment fonctionne un marais, cas " + n + " ?" :
                    "How does a marsh work, in case " + n + "?";
                return a;
            }
            if (has("Read the text below. Write one question"))
            {
                a.text = french ? "Comment les zones humides gardent-elles l'eau, cas " + n + " ?" :
                    "How do wetlands keep water, in case " + n + "?";
                return a;
            }
            if (has("Write the next question"))
            {
                a.text = french ? "Et quels oiseaux y vivent, cas " + n + " ?" :
                    "And which birds live there, in case " + n + "?";
                return a;
            }
            // A long answer, of some 700 bytes, which a judge reads two of at the bounds of the test (D18).
            if (mode == 4)
            {
                a.text = "Photosynthesis lets plants turn sunlight into chemical energy inside the chloroplasts, "
                    "releasing the oxygen we breathe. The light reactions split water and store energy in ATP and "
                    "NADPH, while the Calvin cycle fixes carbon dioxide into sugars that feed the whole plant. Leaves "
                    "open their stomata to take in the gas they need, and close them in the heat of the day to keep "
                    "their water. Chlorophyll absorbs red and blue light and reflects green, which gives forests and "
                    "fields their colour. Without this process, the food chains of the planet would lose their first "
                    "link, and the air would slowly lose its oxygen. Seasons, latitude and the age of a leaf all "
                    "change how fast a plant can work. Case " + n + ".";
                return a;
            }
            if (mode == 1)
            {
                a.text = french ? "La photosynth\xC3\xA8se permet aux plantes de transformer la lumi\xC3\xA8re du "
                    "soleil en \xC3\xA9nergie chimique dans les chloroplastes, en lib\xC3\xA9rant de "
                    "l'oxyg\xC3\xA8ne. Cas " + n + "." :
                    "Photosynthesis lets plants turn sunlight into chemical energy inside the chloroplasts, releasing "
                    "the oxygen we breathe. Case " + n + ".";
                return a;
            }
            const std::string year = mode == 2 ? "Cette ann\xC3\xA9" "e-l\xC3\xA0" : "En 2024";
            const std::string surface = mode == 2 ? "de nombreux" : "1 250";
            if (has("into German") || has("en allemand"))
            {
                a.text = "Die S\xC3\xBCmpfe halten das Wasser bei Regen zur\xC3\xBC" "ck und geben es im Sommer nach "
                    "und nach wieder ab. Im Jahr 2024 z\xC3\xA4hlte man dort etwa 1.250 Hektar, davon die "
                    "H\xC3\xA4lfte unter Schutz, und der Plan will die Ufer wiederherstellen und die Zugv\xC3\xB6gel "
                    "beobachten. Fall " + n + ".";
                return a;
            }
            if (has("into French"))
            {
                a.text = "Les marais retiennent l'eau lors des pluies puis la lib\xC3\xA8rent peu \xC3\xA0 peu quand "
                    "vient l'\xC3\xA9t\xC3\xA9. " + year + ", on y recensait quelque " + surface + " hectares, dont "
                    "une moiti\xC3\xA9 prot\xC3\xA9g\xC3\xA9" "e, et le plan pr\xC3\xA9voit de restaurer les berges "
                    "et de suivre les oiseaux migrateurs. Cas " + n + ".";
                return a;
            }
            if (has("en anglais"))
            {
                a.text = "The marshes hold water when it rains and free it little by little in summer. " +
                    std::string(mode == 2 ? "That year" : "In 2024") + " some " + (mode == 2 ? "many" : "1,250") +
                    " hectares were counted there, half of them protected, and the plan means to restore the banks "
                    "and to follow the migrating birds. Case " + n + ".";
                return a;
            }
            if (has("Continue the following text") || has("Poursuis le texte suivant"))
            {
                a.text = french ? "Ces milieux accueillent aussi de nombreux oiseaux migrateurs, et les communes y "
                    "limitent le drainage pour restaurer les berges des marais. Suite " + n + "." :
                    "These places also welcome many migrating birds, and the towns there limit the drainage to restore "
                    "the banks of the marshes. Sequel " + n + ".";
                return a;
            }
            if (has("Write a paragraph of prose from the following notes") || has("dige un paragraphe en prose"))
            {
                a.text = french ? "Le plan de gestion pr\xC3\xA9voit trois mesures : restaurer les berges des "
                    "\xC3\xA9tangs, limiter le drainage agricole et, enfin, suivre les oiseaux migrateurs afin de "
                    "pr\xC3\xA9server le marais. Version " + n + "." :
                    "The management plan sets out three measures: restore the banks of the ponds, limit agricultural "
                    "drainage and, at last, follow the migrating birds so as to preserve the marsh. Version " + n + ".";
                return a;
            }
            a.text = french ? "Les zones humides gardent l'eau quand il pleut et la rendent peu \xC3\xA0 peu lors de "
                "la saison s\xC3\xA8" "che ; le plan de gestion veut restaurer les berges et suivre les oiseaux "
                "migrateurs. R\xC3\xA9ponse " + n + "." :
                "Wetlands keep water when it rains and give it back little by little in the dry season; the management "
                "plan means to restore the banks and to follow the migrating birds. Answer " + n + ".";
            return a;
        }
    };

    // Documents of a basin with numbers, a title and a list, in French and in English (D18).
    std::vector<std::string> basin_documents()
    {
        return {
            "Les zones humides jouent un r\xC3\xB4le important dans la r\xC3\xA9gulation de l'eau. Elles stockent "
            "l'eau pendant les p\xC3\xA9riodes de pluie et la restituent lentement pendant la saison s\xC3\xA8" "che. "
            "En 2024, le bassin comptait 1 250 hectares de marais, dont la moiti\xC3\xA9 sous protection.\n"
            "Mesures du plan de gestion\n"
            "- Restaurer les berges des \xC3\xA9tangs\n"
            "- Limiter le drainage agricole\n"
            "- Suivre les oiseaux migrateurs",
            "Wetlands play an important part in the regulation of water. They store water during the rainy periods "
            "and release it slowly during the dry season. In 2024, the basin counted 1,250 hectares of marsh, half of "
            "them under protection.\n"
            "Measures of the management plan\n"
            "- Restore the banks of the ponds\n"
            "- Limit agricultural drainage\n"
            "- Follow the migrating birds",
        };
    }

    /*
        The tasks of the synthetic data (D18): a paraphrase through a pivot language, a continuation from the beginning
        of a passage, prose from its notes, instructions and conversations, each marked with its task and its language;
        an answer off its passage or a translation without its numbers is refused, and a plan never writes again what
        a store holds.
    */
    void synthetic_tasks()
    {
        const std::vector<std::string> documents = basin_documents();
        const std::vector<std::string> forbidden;
        distillation_settings s;
        s.languages = {"fr", "en"};
        s.passage_chars = 600;
        s.max_answer_tokens = 256;
        // The dialogues of one task, with their marks.
        struct written
        {
            std::vector<std::vector<dialogue_turn>> dialogues;
            std::vector<example_mark> marks;
            std::vector<std::string> documents;
            distillation_counts counts;
        };
        const auto run = [&](const std::vector<std::string>& tasks, long long mode, unsigned long seed,
                             long long count, const std::set<std::string>& known) {
            written w;
            s.tasks = tasks;
            synthetic_teacher teacher;
            teacher.mode = mode;
            distillation_plan plan(s, documents, forbidden, seed, known);
            plan.generate(count, std::ref(teacher), [] { return false; }, [&](const std::string& d) {
                std::vector<dialogue_turn> turns;
                if (decode_dialogue(d, turns))
                    w.dialogues.push_back(turns);
                w.marks.push_back(plan.last_mark());
                w.documents.push_back(d);
            }, w.counts);
            return w;
        };
        // The dialogues on a passage, the question holding its instruction.
        const auto on_passage = [](const written& w, const std::string& task, const std::string& start_fr,
                                   const std::string& start_en) {
            long long n = 0;
            for (size_t k = 0; k < w.dialogues.size(); ++k)
                if (w.marks[k].task == task && w.dialogues[k].size() == 2 &&
                    (w.dialogues[k][0].text.compare(0, start_fr.size(), start_fr) == 0 ||
                     w.dialogues[k][0].text.compare(0, start_en.size(), start_en) == 0))
                    ++n;
            return n;
        };

        written paraphrases = run({"paraphrase"}, 0, 31, 12, std::set<std::string>());
        bool kept_numbers = true, other_words = true;
        for (size_t k = 0; k < paraphrases.dialogues.size(); ++k)
        {
            if (paraphrases.marks[k].task != "paraphrase")
                continue;
            const std::string& answer = paraphrases.dialogues[k].back().text;
            kept_numbers = kept_numbers && answer.find("2024") != std::string::npos;
            other_words = other_words && answer.find("jouent un r") == std::string::npos &&
                answer.find("play an important part") == std::string::npos;
        }
        check(on_passage(paraphrases, "paraphrase", "Reformule le texte suivant", "Rephrase the following text") > 0 &&
              kept_numbers && other_words && paraphrases.counts.kept > 0,
            "a paraphrase is the passage translated into a pivot language and back, in other words with its numbers "
            "(" + paraphrases.counts.to_json().dump() + ")");

        written dropped = run({"paraphrase", "translation"}, 2, 32, 6, std::set<std::string>());
        long long lost_numbers = 0;
        for (const example_mark& m : dropped.marks)
            lost_numbers += m.task == "paraphrase" || m.task == "translation";
        check(lost_numbers == 0 && dropped.counts.rejected["numbers"] > 0,
            "a paraphrase or a translation that loses a number of its passage is refused (" +
            dropped.counts.to_json().dump() + ")");

        written continuations = run({"continuation"}, 0, 33, 8, std::set<std::string>());
        bool beginning_only = true;
        for (const auto& d : continuations.dialogues)
            beginning_only = beginning_only && d[0].text.find("Mesures du plan") == std::string::npos &&
                d[0].text.find("Measures of the management") == std::string::npos;
        check(on_passage(continuations, "continuation", "Poursuis le texte suivant",
                "Continue the following text") > 0 && beginning_only,
            "a continuation asks for the rest of a passage from its beginning alone (" +
            continuations.counts.to_json().dump() + ")");

        written expansions = run({"expansion"}, 0, 34, 8, std::set<std::string>());
        bool from_notes = true;
        for (size_t k = 0; k < expansions.dialogues.size(); ++k)
        {
            const auto& d = expansions.dialogues[k];
            if (expansions.marks[k].task == "expansion")
                from_notes = from_notes && (d[0].text.find("- Limiter le drainage") != std::string::npos ||
                    d[0].text.find("- Limit agricultural drainage") != std::string::npos) &&
                    d[0].text.find("2024") == std::string::npos;
        }
        check(on_passage(expansions, "expansion", "R\xC3\xA9" "dige un paragraphe", "Write a paragraph of prose") > 0 &&
              from_notes,
            "prose is written from the notes of a passage, its title and its list alone (" +
            expansions.counts.to_json().dump() + ")");

        written instructions = run({"instructions"}, 0, 35, 20, std::set<std::string>());
        std::set<std::string> kinds;
        for (size_t k = 0; k < instructions.dialogues.size(); ++k)
            if (instructions.marks[k].task == "instructions")
                kinds.insert(instructions.dialogues[k][0].text.substr(0, 12));
        check(kinds.size() >= 4, "the instructions on a passage vary: extracting, classifying, rewriting, listing, "
            "comparing (" + std::to_string(kinds.size()) + " kinds seen, " + instructions.counts.to_json().dump() +
            ")");

        written conversations = run({"conversation"}, 0, 36, 8, std::set<std::string>());
        long long four = 0;
        bool marked = true;
        for (size_t k = 0; k < conversations.dialogues.size(); ++k)
        {
            const auto& d = conversations.dialogues[k];
            if (conversations.marks[k].task != "conversation")
                continue;
            four += d.size() == 4 && (d[2].text.find("oiseaux") != std::string::npos ||
                d[2].text.find("birds") != std::string::npos);
            marked = marked && (conversations.marks[k].language == "fr" || conversations.marks[k].language == "en");
        }
        check(four > 0 && marked, "a conversation takes a question on the passage, its answer, a question that follows "
            "up and its answer, marked with its task and its language (" + conversations.counts.to_json().dump() +
            ")");

        written off = run({"summary", "instructions"}, 1, 37, 6, std::set<std::string>());
        long long off_passage = 0;
        for (size_t k = 0; k < off.dialogues.size(); ++k)
            off_passage += off.marks[k].task == "summary" || off.marks[k].task == "instructions";
        check(off_passage == 0 && off.counts.rejected["grounding"] > 0,
            "an answer far from its passage is refused (" + off.counts.to_json().dump() + ")");

        // What a store holds is never written again: the same plan, knowing it, writes none of it.
        std::set<std::string> known;
        for (const std::string& d : instructions.documents)
            known.insert(text_fingerprint(d));
        written again = run({"instructions"}, 0, 35, 20, known);
        bool none_again = true;
        for (const std::string& d : again.documents)
            none_again = none_again && !known.count(text_fingerprint(d));
        check(none_again && again.counts.rejected["duplicate"] > 0,
            "a plan writes nothing a store holds already (" + again.counts.to_json().dump() + ")");

        // A passage without notes takes no expansion.
        distillation_settings plain_settings = s;
        plain_settings.tasks = {"expansion"};
        distillation_plan without_notes(plain_settings, wetland_documents(), forbidden, 38);
        synthetic_teacher teacher;
        distillation_counts counts;
        long long emitted = 0;
        without_notes.generate(4, std::ref(teacher), [] { return false; }, [&](const std::string&) { ++emitted; },
            counts);
        check(emitted == 0 || counts.rejected["passage"] > 0, "a passage without notes is asked for no prose (" +
            counts.to_json().dump() + ")");
    }

    /*
        The judge (D18): each question takes the answers of the settings, the teacher chooses among them by their
        letters, the pair of the answer chosen and of one set aside goes apart, and a choice that cannot be read keeps
        nothing.
    */
    void judged_answers()
    {
        const std::vector<std::string> documents = basin_documents();
        const std::vector<std::string> forbidden;
        distillation_settings s;
        s.languages = {"fr", "en"};
        s.passage_chars = 600;
        s.max_answer_tokens = 256;
        s.tasks = {"summary", "instructions"};
        s.samples = 2;
        s.preferences = true;
        synthetic_teacher teacher;
        distillation_plan plan(s, documents, forbidden, 41);
        std::vector<std::string> answers, pairs;
        distillation_counts counts;
        plan.generate(10, std::ref(teacher), [] { return false; }, [&](const std::string& d) {
            std::vector<dialogue_turn> turns;
            if (decode_dialogue(d, turns))
                answers.push_back(turns.back().text);
        }, counts, [&](const std::string& pair) { pairs.push_back(pair); });
        bool chosen = true, apart = true;
        for (size_t k = 0; k < pairs.size(); ++k)
        {
            std::string question, best, worst;
            std::vector<dialogue_turn> turns;
            chosen = chosen && decode_preference(pairs[k], question, best, worst) &&
                std::find(answers.begin(), answers.end(), best) != answers.end() && best != worst;
            apart = apart && !decode_dialogue(pairs[k], turns);
        }
        check(answers.size() == 10 && !pairs.empty() && counts.preferences == static_cast<long long>(pairs.size()) &&
              chosen && apart && teacher.judged > 0,
            "the teacher judges two answers to each question, the answer chosen is kept, and the pair of the answer "
            "chosen and of the one set aside goes apart, which no dialogue reads (" + counts.to_json().dump() + ")");

        // A judge that replies in a sentence chooses nothing: no dialogue is kept.
        synthetic_teacher talkative;
        talkative.mode = 3;
        s.preferences = false;
        distillation_plan unread(s, documents, forbidden, 42);
        distillation_counts unread_counts;
        long long kept = 0;
        unread.generate(5, std::ref(talkative), [] { return false; }, [&](const std::string&) { ++kept; },
            unread_counts);
        check(kept == 0 && unread_counts.rejected["judge"] > 0,
            "a choice of the judge that cannot be read keeps no answer (" + unread_counts.to_json().dump() + ")");

        /*
            A judge that names answers while it explains its choice ends on the letters it chose (0.9.0): the last
            one, or the last two when the pairs ask for the best and the worst; the form the request shows names no
            answer.
        */
        const auto answer_of = [](const std::string& request, char letter) {
            const std::string head = std::string("Answer ") + letter + ":\n";
            const size_t at = request.find(head);
            if (at == std::string::npos)
                return std::string();
            const size_t from = at + head.size(), to = request.find("\n\n", from);
            return request.substr(from, to == std::string::npos ? std::string::npos : to - from);
        };
        synthetic_teacher explaining;
        explaining.choice = "Answer [A] reads well, yet [B] is more complete. My choice: [B]";
        distillation_plan explained(s, documents, forbidden, 44);
        distillation_counts explained_counts;
        std::string one_kept;
        explained.generate(1, std::ref(explaining), [] { return false; }, [&](const std::string& d) {
            std::vector<dialogue_turn> turns;
            if (decode_dialogue(d, turns))
                one_kept = turns.back().text;
        }, explained_counts);
        distillation_settings three = s;
        three.preferences = true;
        three.samples = 3;
        synthetic_teacher ranking;
        ranking.choice = "[A] is short and [B] reads well. [C] [A]";
        distillation_plan ranked(three, documents, forbidden, 45);
        distillation_counts ranked_counts;
        std::string pair_question, pair_best, pair_worst;
        ranked.generate(1, std::ref(ranking), [] { return false; }, [](const std::string&) {}, ranked_counts,
            [&](const std::string& pair) { decode_preference(pair, pair_question, pair_best, pair_worst); });
        check(!one_kept.empty() && one_kept == answer_of(explaining.last_judge, 'B') &&
              explaining.last_judge.find("in the form [X], and nothing else") != std::string::npos &&
              !pair_best.empty() && pair_best == answer_of(ranking.last_judge, 'C') &&
              pair_worst == answer_of(ranking.last_judge, 'A') &&
              ranking.last_judge.find("in the form [X] [Y], and nothing else") != std::string::npos,
            "a judge that explains its choice ends on the letters it chose, the best and then the worst for the "
            "pairs (" + explained_counts.to_json().dump() + ", " + ranked_counts.to_json().dump() + ")");
        // A reply of the judge cut at its bound ends on no verdict: no answer is kept on it.
        synthetic_teacher cut;
        cut.choice = "Answer [A] reads well, yet [B] is more complete, and";
        cut.judge_finish = "length";
        distillation_plan cut_plan(s, documents, forbidden, 46);
        distillation_counts cut_counts;
        long long cut_kept = 0;
        cut_plan.generate(3, std::ref(cut), [] { return false; }, [&](const std::string&) { ++cut_kept; }, cut_counts);
        check(cut_kept == 0 && cut.judged > 0 && cut_counts.rejected["judge"] == cut.judged,
            "a reply of the judge cut at its bound chooses nothing (" + cut_counts.to_json().dump() + ")");

        /*
            Four long answers to questions on topics: the judge reads the first two, a third leaving its request beyond
            the bytes of two answers at the bound of a text (8 x 100 + 1024).
        */
        distillation_settings wide;
        wide.languages = {"en"};
        wide.max_answer_tokens = 32;
        wide.passage_chars = 200;
        wide.samples = 4;
        synthetic_teacher lengthy;
        lengthy.mode = 4;
        lengthy.choice = "A";
        distillation_plan topics(wide, std::vector<std::string>(), forbidden, 43);
        distillation_counts topic_counts;
        long long topic_kept = 0;
        topics.generate(3, std::ref(lengthy), [] { return false; }, [&](const std::string&) { ++topic_kept; },
            topic_counts);
        check(topic_kept == 3 && lengthy.judged >= 3 && lengthy.last_judge.find("Answer B:") != std::string::npos &&
              lengthy.last_judge.find("Answer C:") == std::string::npos,
            "a judge reads the long answers that two answers at the bound of a text leave room for, two at least (" +
            topic_counts.to_json().dump() + ")");

        // The settings: two answers at least for the pairs, never for the texts of a foundation, whose tasks write
        // texts and stand on documents.
        const auto refused = [](const char* text) {
            try
            {
                distillation_settings::from_json(json::parse_or_null(text));
            }
            catch (const schema_error&)
            {
                return true;
            }
            return false;
        };
        distillation_settings round = s;
        round.preferences = true;
        round.samples = 3;
        const distillation_settings read = distillation_settings::from_json(round.to_json());
        distillation_settings texts;
        texts.documents = true;
        texts.texts = true;
        texts.share = 0.3;
        texts.tasks = {"paraphrase", "continuation"};
        const distillation_settings texts_read = distillation_settings::from_json(texts.to_json());
        check(refused("{\"preferences\":true}") && refused("{\"samples\":5}") &&
              refused("{\"texts\":true,\"tasks\":[\"paraphrase\"]}") &&
              refused("{\"texts\":true,\"documents\":true,\"tasks\":[\"summary\"]}") &&
              refused("{\"texts\":true,\"documents\":true,\"share\":0.6}") &&
              refused("{\"texts\":true,\"documents\":true,\"samples\":2,\"preferences\":true}") &&
              read.samples == 3 && read.preferences && texts_read.texts && texts_read.share == 0.3 &&
              texts_read.tasks == texts.tasks,
            "the answers judged, the pairs of preference and the texts of a foundation keep their bounds");
    }

    /*
        The texts of a foundation (D18): no dialogue, a translation after its source, a continuation after its
        beginning, a paraphrase and prose standing alone, in the languages that hold passages.
    */
    void foundation_texts()
    {
        const std::vector<std::string> documents = basin_documents();
        const std::vector<std::string> forbidden;
        distillation_settings s;
        s.languages = {"fr", "en", "de"};
        s.passage_chars = 600;
        s.max_answer_tokens = 128;
        s.documents = true;
        s.texts = true;
        s.tasks = {"translation", "paraphrase", "continuation", "expansion"};
        synthetic_teacher teacher;
        distillation_plan plan(s, documents, forbidden, 51);
        std::map<std::string, long long> by_task;
        bool no_dialogue = true, translations_after_source = true, continuations_after_beginning = true, known = true;
        distillation_counts counts;
        plan.generate(24, std::ref(teacher), [] { return false; }, [&](const std::string& d) {
            std::vector<dialogue_turn> turns;
            no_dialogue = no_dialogue && !decode_dialogue(d, turns) && d.find('\x1e') == std::string::npos;
            const example_mark& m = plan.last_mark();
            ++by_task[m.task];
            known = known && (m.language == "fr" || m.language == "en" || m.language == "de");
            if (m.task == "translation")
                translations_after_source = translations_after_source &&
                    (d.compare(0, 20, documents[0].substr(0, 20)) == 0 ||
                     d.compare(0, 20, documents[1].substr(0, 20)) == 0) && d.find("\n\n") != std::string::npos;
            if (m.task == "continuation")
                continuations_after_beginning = continuations_after_beginning &&
                    (d.compare(0, 30, documents[0].substr(0, 30)) == 0 ||
                     d.compare(0, 30, documents[1].substr(0, 30)) == 0) &&
                    (d.find("Ces milieux") != std::string::npos || d.find("These places") != std::string::npos);
        }, counts);
        check(counts.kept == 24 && no_dialogue && by_task.size() == 4 && translations_after_source &&
              continuations_after_beginning && known,
            "a foundation writes texts, no dialogue: a translation after its source, a continuation after its "
            "beginning, a paraphrase and prose, in the languages that hold passages (" + counts.to_json().dump() +
            ")");

        // A translation goes to any language of the settings, one that holds no passage included.
        distillation_settings french = s;
        french.languages = {"fr", "de"};
        french.tasks = {"translation"};
        distillation_plan into_german(french, std::vector<std::string>(1, documents[0]), forbidden, 52);
        distillation_counts german_counts;
        bool german = true;
        into_german.generate(4, std::ref(teacher), [] { return false; }, [&](const std::string& d) {
            german = german && into_german.last_mark().language == "de" && d.find("Zugv") != std::string::npos;
        }, german_counts);
        check(german_counts.kept == 4 && german,
            "a foundation translates its passages into a language of the session that holds none (" +
            german_counts.to_json().dump() + ")");
    }

    // The marks and the pairs in the store (D18).
    void store_marks()
    {
        const std::string root = "distillation-marks-" + to_hex(random_bytes(4));
        const std::string install = to_hex(random_bytes(16));
        albireo::make_dirs(root);
        {
            workspace::create(albireo::join_path(root, "workspace"), install);
            journal j(albireo::join_path(root, "training.db"));
            workspace ws(albireo::join_path(root, "workspace"), install, j, 1LL << 30);
            const std::string session = to_hex(random_bytes(16));
            const std::string data_key = random_bytes(32);
            const auto sealer = [&](const std::string& folder) {
                return [data_key, session, folder](const std::string& name, const std::string& bytes) {
                    return seal_dialogue_batch(data_key, session, folder + name, bytes);
                };
            };
            const auto opener = [&](const std::string& folder) {
                return [data_key, session, folder](const std::string& name, const std::string& sealed) {
                    std::string bytes;
                    if (!open_dialogue_batch(data_key, session, folder + name, sealed, bytes))
                        throw std::runtime_error("a batch that does not open under its name");
                    return bytes;
                };
            };
            dialogue_store dialogues(ws, j, sealer(""), opener(""), session, "corpus/" + session + "/dialogues");
            dialogue_store pairs(ws, j, sealer("preferences/"), opener("preferences/"), session,
                "corpus/" + session + "/preferences", true);
            const std::string tag = teacher_tag(random_bytes(32), "teacher-a");
            const std::string one = encode_dialogue({{"question", "Q1"}, {"answer", "A1"}});
            const std::string two = encode_dialogue({{"question", "Q2"}, {"answer", "A2"}});
            dialogues.add({one}, tag);
            dialogues.add({one, two}, tag, {"key-1", ""}, {{"summary", "fr"}, {"conversation", "en"}});
            std::vector<std::pair<std::string, std::string>> seen;
            dialogues.for_each_marked({"key-1"}, [&](std::string& d, const example_mark& m) {
                seen.push_back({d, m.task + "/" + m.language});
                return true;
            });
            check(seen.size() == 3 && seen[0].second == "/" && seen[1].second == "summary/fr" &&
                  seen[2].second == "conversation/en" && seen[2].first == two,
                "a batch keeps the task and the language of each dialogue, a batch written before the marks none");
            bool bad_mark = false;
            try { dialogues.add({one}, tag, {}, {{"Summary!", "fr"}}); }
            catch (const std::invalid_argument&) { bad_mark = true; }
            const std::set<std::string> prints = dialogues.fingerprints({"key-1"});
            check(bad_mark && prints.size() == 2 && prints.count(text_fingerprint(one)) &&
                  prints.count(text_fingerprint(two)) && dialogues.bytes() > 0,
                "a mark keeps its form, and the store gives the fingerprints and the size of what it holds");
            {
                // A dialogue with the probabilities of its teacher is known by its turns alone (0.17.0).
                dialogue_turn answer{"answer", "A1"};
                answer.scores = encode_teacher_scores({1, 1}, {-0.25f, -0.5f});
                const std::string scored = encode_dialogue({{"question", "Q1"}, answer});
                dialogue_store store(ws, j, sealer(""), opener(""), session, "corpus/" + session + "/scored");
                store.add({scored}, tag, {"key-1"});
                const std::set<std::string> scored_prints = store.fingerprints({"key-1"});
                check(scored != one && scored_prints.size() == 1 && scored_prints.count(text_fingerprint(one)),
                    "a dialogue with the probabilities of its teacher has the fingerprint of its turns");
            }
            // A batch written again on the documents still held keeps the marks of its dialogues.
            dialogues.drop_stale({"key-2"});
            seen.clear();
            dialogues.for_each_marked(std::set<std::string>(), [&](std::string& d, const example_mark& m) {
                seen.push_back({d, m.task + "/" + m.language});
                return true;
            });
            check(seen.size() == 2 && seen[1].first == two && seen[1].second == "conversation/en",
                "a batch written again keeps the marks of the dialogues it keeps");
            // The pairs stay in a store of their own: neither store opens the batches of the other.
            const std::string pair = encode_preference("Q1", "A1", "a worse A1");
            pairs.add({pair}, tag, {"key-1"}, {{"summary", "fr"}});
            pairs.ensure_canonical("fr");
            std::vector<std::string> read;
            pairs.for_each([&](std::string& d) { read.push_back(d); return true; });
            std::string moved;
            for (const file_entry& e : j.files(session))
                if (e.path.find("/preferences/teacher-") != std::string::npos)
                    moved = ws.read_file(e.path, 1 << 20);
            const std::string name = "teacher-" + tag + "-000009-1.bin";
            ws.write_file(session, "corpus/" + session + "/dialogues/" + name, moved);
            bool moved_refused = false;
            try { dialogues.generated_documents(); }
            catch (const workspace_error&) { moved_refused = true; }
            ws.remove_file("corpus/" + session + "/dialogues/" + name);
            // A batch of dialogues sealed as a pair is no pair either.
            ws.write_file(session, "corpus/" + session + "/preferences/" + name,
                seal_dialogue_batch(data_key, session, "preferences/" + name,
                "ATD3\n0\n1\n-1 summary fr " + std::to_string(one.size()) + "\n" + one));
            bool dialogue_refused = false;
            try { pairs.generated_documents(); }
            catch (const workspace_error&) { dialogue_refused = true; }
            ws.remove_file("corpus/" + session + "/preferences/" + name);
            check(read.size() == 1 && read[0] == pair && pairs.count() == 1 && moved_refused && dialogue_refused,
                "the pairs of preference stay in a store of their own, without dialogues written beforehand, and "
                "neither store opens the batches of the other");
            const long long dropped = pairs.drop_stale({"key-2"});
            check(dropped == 1 && pairs.count() == 0, "a pair on a document gone leaves with it");
        }
        albireo::remove_tree(root);
    }

    /*
        The passages of the documents (0.9.0): their numbers of pages, running heads and tables of contents left out, a
        word cut at the end of a line joined again, the lines of a sentence wrapped joined, a paragraph met twice kept
        once, a passage that names an assistant left out before any question, and the copies a quoting task may hold.
    */
    void passages_of_documents()
    {
        const std::string head = "Rapport annuel du syndicat des eaux - document interne\n";
        const std::string body =
            "Les zones humides jouent un r\xC3\xB4le important dans la r\xC3\xA9" "gu-\n"
            "lation de l'eau du bassin versant. Elles stockent l'eau pendant les p\xC3\xA9riodes de pluie\n"
            "et la restituent lentement pendant la saison s\xC3\xA8" "che, ce qui soutient les rivi\xC3\xA8res.\n";
        const std::vector<std::string> documents = {
            head + "Sommaire\nIntroduction .......... 3\nLe bassin .......... 7\n\n" + body + "\nPage 1 sur 3\n" +
            head + "\nLes marais du bassin abritent de nombreux oiseaux migrateurs qui s'y arr\xC3\xAAtent chaque "
            "printemps et chaque automne, et les communes y limitent le drainage agricole.\n- 2 -\n" + head +
            "\n12 450 | 13 980 | 15 120 | 16 800\n\nLe service compare chaque mois ses r\xC3\xA9ponses \xC3\xA0 "
            "celles de " + rot13("PungTCG") + " pour juger de la qualit\xC3\xA9 des avis rendus aux usagers du bassin "
            "et des d\xC3\xA9lais de r\xC3\xA9ponse.\n",
            body,
        };
        distillation_settings s;
        s.languages = {"fr"};
        s.passage_chars = 400;
        s.tasks = {"summary"};
        std::vector<std::string> forbidden;
        distillation_plan plan(s, documents, forbidden, 31);
        std::set<std::string> passages;
        distillation_counts counts;
        task_teacher teacher;
        plan.generate(6, [&](const std::string& instructions, const std::string& question, long long tokens,
                              double temperature, unsigned long seed) {
            const size_t cut = question.find("\n\n");
            if (cut != std::string::npos)
                passages.insert(question.substr(cut + 2));
            return teacher(instructions, question, tokens, temperature, seed);
        }, [] { return false; }, [](const std::string&) {}, counts);
        bool joined = false, furniture = false, named = false;
        for (const std::string& p : passages)
        {
            joined = joined || p.find("r\xC3\xA9gulation de l'eau du bassin versant. Elles stockent l'eau pendant les "
                "p\xC3\xA9riodes de pluie et la restituent") != std::string::npos;
            furniture = furniture || p.find("document interne") != std::string::npos ||
                p.find("Page 1 sur 3") != std::string::npos || p.find("..........") != std::string::npos ||
                p.find("- 2 -") != std::string::npos || p.find("12 450") != std::string::npos;
            named = named || p.find("qualit\xC3\xA9 des avis") != std::string::npos;
        }
        const std::map<std::string, long long>& aside = plan.set_aside();
        const auto count = [&](const char* why) {
            const auto at = aside.find(why);
            return at == aside.end() ? 0LL : at->second;
        };
        check(plan.passages() == 1 && joined && !furniture && !named && count("furniture") >= 7 &&
            count("duplicate") == 1 && count("name") == 1,
            "the passages are whole paragraphs, a word cut at the end of a line and a wrapped sentence joined, without "
            "the numbers of pages, the running heads, the table of contents and the rows of numbers, a paragraph met "
            "twice kept once and a passage that names an assistant left out (" + std::to_string(plan.passages()) +
            " passages, " + std::to_string(count("furniture")) + " lines around the text)");

        // An explanation may quote a run of its passage within its own words; a summary may not.
        const std::string passage = "Les zones humides jouent un r\xC3\xB4le important dans la r\xC3\xA9gulation de "
            "l'eau. Elles stockent l'eau pendant les p\xC3\xA9riodes de pluie et la restituent lentement pendant la "
            "saison s\xC3\xA8" "che, ce qui soutient le d\xC3\xA9" "bit des rivi\xC3\xA8res en \xC3\xA9t\xC3\xA9.";
        const std::string quoting = "Le texte explique que les zones humides servent de r\xC3\xA9serve : comme il "
            "le dit, elles stockent l'eau pendant les p\xC3\xA9riodes de pluie et la restituent lentement pendant la "
            "saison s\xC3\xA8" "che. Cette fonction r\xC3\xA9gulatrice limite les crues en hiver, soutient le "
            "d\xC3\xA9" "bit des cours d'eau en \xC3\xA9t\xC3\xA9 et rend les communes du bassin moins "
            "vuln\xC3\xA9rables aux s\xC3\xA9" "cheresses qui reviennent plus souvent depuis quelques "
            "ann\xC3\xA9" "es, ce que les agriculteurs observent aussi.";
        for (const char* task : {"explanation", "summary"})
        {
            distillation_settings one;
            one.languages = {"fr"};
            one.passage_chars = 400;
            one.tasks = {task};
            distillation_plan quoted(one, {passage}, forbidden, 32);
            distillation_counts quote_counts;
            long long kept = 0;
            quoted.generate(4, [&](const std::string&, const std::string&, long long, double, unsigned long) {
                teacher_answer a;
                a.ok = true;
                a.finish = "stop";
                a.text = quoting;
                return a;
            }, [] { return false; }, [&](const std::string&) { kept += quoted.last_mark().task == task; },
                quote_counts);
            check(std::string(task) == "explanation" ? kept >= 1 : kept == 0 && quote_counts.rejected["copy"] > 0,
                std::string("an answer quoting thirteen words of its passage among its own words is ") +
                (std::string(task) == "explanation" ? "kept for an explanation" : "refused for a summary") + " (" +
                quote_counts.to_json().dump() + ")");
        }
    }

namespace
{
    /*
        The probabilities of the teachers (0.17.0): the scores of an answer travel in base64 with its dialogue, read
        back as written and refused out of their form; a part of scores goes with an answer alone, and the text a
        tokenizer learns from holds none. A generation that asks for them has the teacher score each answer it keeps,
        after the turns before it and the instructions it answered under, the calls of tools left out; scores that
        do not fit their answer leave it without them, and a teacher that gives none is asked no more, its dialogues
        kept all the same.
    */
    void probabilities()
    {
        const std::vector<int> bytes = {3, 1, 7, 65535};
        const std::vector<float> values = {-0.25f, 0.0f, -12.5f, -1e-6f};
        const std::string scores = encode_teacher_scores(bytes, values);
        std::vector<int> b;
        std::vector<float> v;
        check(!scores.empty() && decode_teacher_scores(scores, b, v) && b == bytes && v == values,
            "the scores of an answer are read back as written");
        check(encode_teacher_scores({1, 0}, {-1.0f, -1.0f}).empty() && encode_teacher_scores({1}, {0.5f}).empty() &&
            encode_teacher_scores({1}, {std::numeric_limits<float>::quiet_NaN()}).empty() &&
            encode_teacher_scores({1, 2}, {-1.0f}).empty() && encode_teacher_scores({}, {}).empty(),
            "scores out of their form are not written: a token of no byte, a probability above one or none");
        const std::string positive = encode_teacher_scores({4}, {-1.0f});
        std::string forged = positive;
        forged[1] = '*';
        const std::string cut = scores.substr(0, scores.size() - 4);
        const std::string unpadded = scores.substr(0, scores.size() - 1);
        check(!decode_teacher_scores(forged, b, v) && b.empty() && !decode_teacher_scores(unpadded, b, v) &&
            !decode_teacher_scores("", b, v) && !decode_teacher_scores("AAAAAAAA", b, v) &&
            decode_teacher_scores(cut, b, v) == false,
            "scores out of their form are refused: another alphabet, no padding, a token of no byte, a partial token");

        dialogue_turn q{"question", "What is a wetland?"}, a{"answer", "A wet land."};
        a.scores = encode_teacher_scores({2, 4, 5}, {-1.0f, -2.0f, -0.5f});
        const std::string document = encode_dialogue({q, a});
        std::vector<dialogue_turn> turns;
        check(decode_dialogue(document, turns) && turns.size() == 2 && turns[1].scores == a.scores &&
            turns[0].scores.empty() && turns[1].text == a.text, "the scores of an answer travel with its dialogue");
        check(plain_text(document) == "What is a wetland?\nA wet land.\n",
            "the text a tokenizer learns from holds no score");
        check(without_scores(document) == encode_dialogue({q, {"answer", "A wet land."}}) &&
            without_scores("plain text") == "plain text", "a dialogue is known without the scores of its answers");
        /*
            Binary streams where a dialogue is read (0.19.0): random bytes, and a dialogue with bytes changed, inserted
            or cut, are no dialogue or one whose turns are text, never a crash; random scores are refused or read with
            as many probabilities as tokens.
        */
        {
            dlib::rand rnd(32);
            bool consistent = true;
            int read = 0;
            for (int k = 0; k < 3000; ++k)
            {
                std::string d = document;
                if (k < 1000)
                {
                    d.assign(1 + rnd.get_random_32bit_number() % 300, '\0');
                    for (char& c : d)
                        c = static_cast<char>(rnd.get_random_32bit_number() & 0xff);
                    if (k % 2 == 0)
                        d[0] = dialogue_record;
                }
                else
                {
                    const size_t at = rnd.get_random_32bit_number() % d.size();
                    const char c = static_cast<char>(rnd.get_random_32bit_number() & 0xff);
                    if (k % 3 == 0)
                        d[at] = c;
                    else if (k % 3 == 1)
                        d.insert(at, 1, c);
                    else
                        d.resize(at);
                }
                std::vector<dialogue_turn> got;
                if (decode_dialogue(d, got))
                {
                    ++read;
                    for (const dialogue_turn& t : got)
                        consistent = consistent && utf8_text(t.text);
                }
                // Scores of random bytes, then of random base64 of every length of whole groups.
                static const char base64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                std::string encoded(4 * (1 + rnd.get_random_32bit_number() % 24), 'A');
                for (char& c : encoded)
                    c = base64[rnd.get_random_32bit_number() % 64];
                for (const std::string& scores : {d.substr(0, 64), encoded})
                {
                    std::vector<int> sb;
                    std::vector<float> sv;
                    if (decode_teacher_scores(scores, sb, sv))
                        consistent = consistent && sb.size() == sv.size();
                }
            }
            check(consistent, "random bytes and damaged dialogues are no dialogue or one of text turns (" +
                std::to_string(read) + " read of 3000), and random scores hold a probability for each token");
        }
        dialogue_turn scored_question = q;
        scored_question.scores = a.scores;
        check(encode_dialogue({scored_question, a}).empty() && !decode_dialogue(std::string(1, dialogue_record) +
            "question" + dialogue_unit + "Why?" + dialogue_record + "scores" + dialogue_unit + a.scores +
            dialogue_record + "answer" + dialogue_unit + "Because.", turns) &&
            !decode_dialogue(document + dialogue_record + "scores" + dialogue_unit + a.scores, turns),
            "a question carries no scores, and an answer one part of scores at most");

        teacher_scores fit;
        fit.ok = true;
        fit.bytes = {2, 4, 5};
        fit.log_probs = {-1.0f, -2.0f, -0.5f};
        teacher_scores longer = fit;
        longer.bytes[2] = 6;
        teacher_scores positive_score = fit;
        positive_score.log_probs[0] = 0.25f;
        check(check_scores(fit, a.text).empty() && check_scores(longer, a.text) == "bytes" &&
            check_scores(positive_score, a.text) == "value" && check_scores(teacher_scores(), a.text) == "error",
            "the scores of an answer write its bytes, with log probabilities of 0 at most");

        distillation_settings s;
        s.languages = {"fr", "en"};
        s.passage_chars = 400;
        s.probabilities = true;
        check(distillation_settings::from_json(s.to_json()).probabilities, "the settings carry the probabilities");
        json with_texts = s.to_json();
        with_texts["texts"] = true;
        with_texts["documents"] = true;
        with_texts["tasks"] = json::array();
        with_texts["tasks"].push_back("paraphrase");
        bool refused = false;
        try
        {
            distillation_settings::from_json(with_texts);
        }
        catch (const schema_error&)
        {
            refused = true;
        }
        check(refused, "the texts of a foundation carry no probabilities");

        // A scorer that gives each byte of an answer a token, and notes what it was asked.
        struct scorer
        {
            long long asked = 0, cygnus = 0;
            std::map<size_t, long long> before_sizes;
            bool questions_last = true;
            teacher_scores operator()(const std::string& instructions, const std::vector<dialogue_turn>& before,
                const std::string& answer)
            {
                ++asked;
                cygnus += instructions.find("Cygnus") != std::string::npos;
                ++before_sizes[before.size()];
                questions_last = questions_last && !before.empty() && before.back().role == "question" &&
                    before.front().role == "question";
                teacher_scores out;
                out.ok = true;
                for (size_t k = 0; k < answer.size(); ++k)
                {
                    out.bytes.push_back(1);
                    out.log_probs.push_back(-0.5f);
                }
                return out;
            }
        };
        // The answers of the dialogues emitted, those that carry scores that write them, and those of tools.
        struct tally
        {
            long long answers = 0, scored = 0, tools = 0, tool_scores = 0, conversations = 0;
            void add(const std::string& d)
            {
                std::vector<dialogue_turn> turns;
                if (!decode_dialogue(d, turns))
                    return;
                const bool tool = turns[0].text.compare(0, 7, "Tools:\n") == 0;
                tools += tool;
                conversations += turns.size() == 4;
                for (size_t k = 1; k < turns.size(); k += 2)
                {
                    ++answers;
                    std::vector<int> sb;
                    std::vector<float> sv;
                    scored += decode_teacher_scores(turns[k].scores, sb, sv) && sb.size() == turns[k].text.size();
                    tool_scores += tool && !turns[k].scores.empty();
                }
            }
        };
        {
            test_teacher teacher;
            scorer sc;
            tally t;
            distillation_plan plan(s, wetland_documents(), forbidden_names({"zephyrine-2.0-mini-7a1b"}), 11);
            distillation_counts counts;
            plan.generate(40, std::ref(teacher), [] { return false; }, [&](const std::string& d) { t.add(d); },
                counts, {}, std::ref(sc));
            check(counts.kept == 40 && t.answers == 40 && t.scored == 40 && counts.scored == 40 && sc.asked == 40 &&
                sc.cygnus == 40 && sc.before_sizes[1] == 40 && sc.questions_last, "the teacher scores each answer it "
                "keeps, after its question, under the instructions of Cygnus (" + counts.to_json().dump() + ")");
        }
        {
            s.tasks = {"tool_calls"};
            task_teacher teacher;
            scorer sc;
            tally t;
            distillation_plan plan(s, wetland_documents(), std::vector<std::string>(), 12);
            distillation_counts counts;
            plan.generate(30, std::ref(teacher), [] { return false; }, [&](const std::string& d) { t.add(d); },
                counts, {}, std::ref(sc));
            check(t.tools > 0 && t.tool_scores == 0 && t.scored == t.answers - t.tools && counts.scored == t.scored,
                "the calls of tools, which the component writes again, carry no scores (" + std::to_string(t.tools) +
                " calls)");
        }
        {
            s.tasks = {"conversation"};
            s.passage_chars = 600;
            s.max_answer_tokens = 256;
            synthetic_teacher teacher;
            scorer sc;
            tally t;
            distillation_plan plan(s, basin_documents(), std::vector<std::string>(), 8);
            distillation_counts counts;
            plan.generate(24, std::ref(teacher), [] { return false; }, [&](const std::string& d) { t.add(d); },
                counts, {}, std::ref(sc));
            check(t.conversations > 0 && t.scored == t.answers && sc.before_sizes[3] == t.conversations &&
                sc.questions_last, "each answer of a conversation is scored after the turns before it (" +
                std::to_string(t.conversations) + " conversations)");
        }
        s.tasks = {"summary", "explanation", "questions"};
        s.passage_chars = 400;
        s.max_answer_tokens = 512;
        const std::vector<std::string> documents = wetland_documents();
        const std::vector<std::string> forbidden;
        test_teacher teacher;

        long long unavailable_calls = 0;
        const teacher_scoring none = [&](const std::string&, const std::vector<dialogue_turn>&, const std::string&) {
            ++unavailable_calls;
            teacher_scores out;
            out.error = "unavailable";
            return out;
        };
        distillation_plan second(s, documents, forbidden, 12);
        distillation_counts c2;
        long long kept = 0, carried = 0;
        second.generate(20, std::ref(teacher), [] { return false; }, [&](const std::string& d) {
            ++kept;
            carried += d.find(std::string(1, dialogue_record) + "scores") != std::string::npos;
        }, c2, {}, none);
        check(kept == 20 && carried == 0 && unavailable_calls == 1 && c2.unscored["unavailable"] == 1 &&
            c2.scored == 0, "a teacher that gives no probabilities is asked once, its dialogues kept without them");

        const teacher_scoring wrong = [&](const std::string&, const std::vector<dialogue_turn>&,
                                          const std::string& answer) {
            teacher_scores out;
            out.ok = true;
            out.bytes = {static_cast<int>(answer.size()) + 1};
            out.log_probs = {-1.0f};
            return out;
        };
        distillation_plan third(s, documents, forbidden, 13);
        distillation_counts c3;
        carried = 0;
        third.generate(10, std::ref(teacher), [] { return false; }, [&](const std::string& d) {
            carried += d.find(std::string(1, dialogue_record) + "scores") != std::string::npos;
        }, c3, {}, wrong);
        check(carried == 0 && c3.unscored["scores"] > 0 && c3.kept == 10,
            "scores that do not write their answer leave it without them");
    }
}

int main()
{
    try
    {
        written_beforehand();
        answers();
        settings_and_shares();
        generation();
        tasks_on_passages();
        checks_of_tasks();
        store();
        synthetic_tasks();
        judged_answers();
        foundation_texts();
        store_marks();
        passages_of_documents();
        probabilities();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL exception: %s\n", e.what());
        ++failures;
    }
    std::printf(failures == 0 ? "PASSED: 0 failure(s)\n" : "FAILED: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
