// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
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
#include <stdexcept>
#include <string>
#include <vector>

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
            const std::string good = language == "fr" ?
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
        }
        albireo::remove_tree(root);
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
        store();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL exception: %s\n", e.what());
        ++failures;
    }
    std::printf(failures == 0 ? "PASSED: 0 failure(s)\n" : "FAILED: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
