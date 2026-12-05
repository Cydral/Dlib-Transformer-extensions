// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training: the icon of the component in the notification area, its window and the agent of
    the session.
        albireo-training                 the icon, started in every session by the Run key
        albireo-training --open          the icon with its window open, or the window of the icon
                                         already at work in the session
        albireo-training --replace --updated <version>
                                         the icon of a program an update replaced, which the icon
                                         at work starts once the service of the same version
                                         answers: it takes the place of that icon and tells once
                                         which version gave way
        albireo-training --admin <what>  an elevated action sent to the service: "enable on",
                                         "enable off" or "selftest"; started by the window through
                                         the elevation prompt of Windows
        albireo-training --admin -pipe <name>
                                         elevated requests of the roles and of the settings, a JSON
                                         array that the window writes in the pipe it named, which
                                         SYSTEM and the elevated administrators alone open, once it
                                         checked that the client is the copy it started: the grant
                                         of an operator never reaches a command line. The copy
                                         shows what the requests do, the computers they name read
                                         from the service by their keys, and sends them once the
                                         administrator confirms, then shows their answers (the
                                         fingerprint of the master copied to the clipboard, kept
                                         out of its history and of its cloud)
    The agent reports to the service, every 500 ms, the age of the last input of the session
    (GetLastInputInfo) and whether a program runs in full screen or a presentation is shown
    (SHQueryUserNotificationState). Closing the icon ends the agent: the service then counts the
    session as active and computes nothing while it stays open.
    The window shows the tabs State, Workspace, Resources, Master, Student, Observation and Settings in
    the language of Windows among English, French, German, Italian and Spanish, refreshed every second
    while it is visible, a text being replaced only when it changes. The tabs of the roles carry the
    fields and the buttons of their requests: create a session, assign the computers waiting, exclude and
    readmit them, pause and resume the session, copy the fingerprint of the master, dissolve the session,
    export its model and purge it; the name and the availability of this computer, join the session of
    the master, leave it, take an inventory; the address of the relay, the grant of its operator and the
    identity of the master this computer leads or follows.
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <sddl.h>
#include <shellapi.h>
#include <windowsx.h>
#include <shlobj.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <cwctype>
#include <map>
#include <set>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "../../albireo/windows/pe_version.h"
#include "../../albireo/windows/ui.h"

// windows/ui_language.cpp: the language this window shows, which the shared layer of interface reads.
namespace albireo { void set_ui_language(const std::string& code); }

#include "../common/version.h"
#include "resource.h"
#include "service_pipe.h"
#include "../core/channel.h"
#include "../core/grant.h"
#include "../core/keys.h"
#include "../core/policy.h"
#include "model/icon_view.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    const UINT tray_message = WM_APP + 1;
    // An instance started again asks the one at work to show its window, and leaves.
    const UINT open_message = WM_APP + 2;
    // A new icon asks the one at work to leave its place to it (--replace), after an update of its program.
    const UINT replace_message = WM_APP + 3;
    const wchar_t* const tray_class = L"AlbireoTrainingTray";

    // The window of the icon at work in the session: at the top level, or among the windows of messages alone,
    // where the first builds of the icon made it.
    HWND find_tray()
    {
        const HWND top = FindWindowW(tray_class, nullptr);
        return top != nullptr ? top : FindWindowExW(HWND_MESSAGE, nullptr, tray_class, nullptr);
    }
    const UINT_PTR refresh_timer = 1;
    // The moving parts of the page of observation, while that page is the one shown.
    const UINT_PTR motion_timer = 2;
    // The reading of the service by the icon, and the blinking of the icon while the component computes.
    const UINT_PTR state_timer = 3, blink_timer = 4;
    enum { id_open = 100, id_quit, id_update, id_tab, id_text, id_enable, id_disable, id_selftest, id_check,
           id_check_failure, id_download, id_field0 = 200, id_action0 = 300, id_pick0 = 400 };
    enum { tab_state, tab_workspace, tab_resources, tab_data, tab_master, tab_student, tab_observation, tab_settings,
           tab_count };

    // ------------------------------------------------------------------------------------------
    // Texts: en, fr, de, it, es.

    int language()
    {
        switch (PRIMARYLANGID(GetUserDefaultUILanguage()))
        {
            case LANG_FRENCH: return 1;
            case LANG_GERMAN: return 2;
            case LANG_ITALIAN: return 3;
            case LANG_SPANISH: return 4;
            default: return 0;
        }
    }

    // The code of that language, which the shared layer of interface reads to write numbers and sizes.
    std::string language_code()
    {
        static const char* codes[] = {"en", "fr", "de", "it", "es"};
        return codes[language()];
    }

    std::wstring tr(const std::string& key)
    {
        static const std::map<std::string, std::array<const char*, 5>> texts = {
            {"open", {"Open Albireo-Training", "Ouvrir Albireo-Training", "Albireo-Training \xC3\xB6" "ffnen",
                      "Apri Albireo-Training", "Abrir Albireo-Training"}},
            {"quit", {"Quit (no computation while this session stays open)",
                      "Quitter (aucun calcul tant que cette session reste ouverte)",
                      "Beenden (keine Berechnung, solange diese Sitzung ge\xC3\xB6" "ffnet bleibt)",
                      "Esci (nessun calcolo finch\xC3\xA9 questa sessione resta aperta)",
                      "Salir (ning\xC3\xBAn c\xC3\xA1lculo mientras esta sesi\xC3\xB3n siga abierta)"}},
            {"tab_state", {"State", "\xC3\x89tat", "Status", "Stato", "Estado"}},
            {"tab_workspace", {"Workspace", "Espace de travail", "Arbeitsbereich", "Spazio di lavoro",
                               "Espacio de trabajo"}},
            {"tab_resources", {"Resources", "Ressources", "Ressourcen", "Risorse", "Recursos"}},
            {"note_state", {"The two roles of this computer, and what the service does with them.",
                         "Les deux r\xC3\xB4les de cet ordinateur et ce que le service en fait.",
                         "Die beiden Rollen dieses Rechners und was der Dienst damit macht.",
                         "I due ruoli di questo computer e che cosa ne fa il servizio.",
                         "Los dos papeles de este ordenador y lo que el servicio hace con ellos."}},
            {"note_workspace", {"Where the component writes, and how much room it takes there.",
                             "O\xC3\xB9 le composant \xC3\xA9" "crit, et la place qu'il y prend.",
                             "Wohin die Komponente schreibt und wie viel Platz sie dort nimmt.",
                             "Dove il componente scrive e quanto spazio vi occupa.",
                             "D\xC3\xB3nde escribe el componente y cu\xC3\xA1nto espacio ocupa."}},
            {"note_resources", {"What the sensors of this computer report to the service.",
                             "Ce que les capteurs de cet ordinateur rapportent au service.",
                             "Was die Sensoren dieses Rechners dem Dienst melden.",
                             "Quello che i sensori di questo computer riferiscono al servizio.",
                             "Lo que los sensores de este ordenador informan al servicio."}},
            {"note_data", {"What this computer accepts to read, and what it lets out of it.",
                        "Ce que cet ordinateur accepte de lire, et ce qu'il en laisse sortir.",
                        "Was dieser Rechner zu lesen annimmt und was er davon herausl\xC3\xA4sst.",
                        "Quello che questo computer accetta di leggere e che cosa ne lascia uscire.",
                        "Lo que este ordenador acepta leer y lo que deja salir de ello."}},
            {"note_master", {"The dialogues your teachers write, then the session that distills them.",
                          "Les dialogues que vos enseignants \xC3\xA9" "crivent, puis la session qui les distille.",
                          "Die Dialoge, die Ihre Lehrer schreiben, dann die Sitzung, die sie destilliert.",
                          "I dialoghi che i vostri insegnanti scrivono, poi la sessione che li distilla.",
                          "Los di\xC3\xA1logos que escriben sus maestros, y la sesi\xC3\xB3n que los destila."}},
            {"note_student", {"The session this computer trains for, and the corpus it brings to it.",
                           "La session pour laquelle cet ordinateur entra\xC3\xAEne, et le corpus qu'il y apporte.",
                           "Die Sitzung, f\xC3\xBCr die dieser Rechner trainiert, und das Korpus, das er mitbringt.",
                           "La sessione per cui questo computer allena e il corpus che vi porta.",
                           "La sesi\xC3\xB3n para la que entrena este ordenador y el corpus que aporta."}},
            {"note_observation", {"What the session does now, and what it has done since its first iteration.",
                               "Ce que la session fait en ce moment, et ce qu'elle a fait depuis sa "
                                   "premi\xC3\xA8re it\xC3\xA9ration.",
                               "Was die Sitzung gerade tut und was sie seit ihrer ersten Iteration getan hat.",
                               "Che cosa fa la sessione adesso e che cosa ha fatto dalla sua prima iterazione.",
                               "Lo que la sesi\xC3\xB3n hace ahora y lo que ha hecho desde su primera "
                                   "iteraci\xC3\xB3n."}},
            {"note_settings", {"The relay this computer talks to, and the grant of its operator.",
                            "Le relais auquel cet ordinateur parle, et l'autorisation de son op\xC3\xA9rateur.",
                            "Das Relais, mit dem dieser Rechner spricht, und die Berechtigung seines Betreibers.",
                            "Il relais con cui questo computer parla e l'autorizzazione del suo operatore.",
                            "El relevo con el que habla este ordenador y la autorizaci\xC3\xB3n de su operador."}},
            {"role_master", {"Master", "Ma\xC3\xAEtre", "Meister", "Maestro", "Maestro"}},
            {"role_student", {"Student", "\xC3\x89l\xC3\xA8ve", "Sch\xC3\xBCler", "Allievo", "Alumno"}},
            {"field_session", {"Session", "Session", "Sitzung", "Sessione", "Sesi\xC3\xB3n"}},
            {"field_identity", {"Identity", "Identit\xC3\xA9", "Identit\xC3\xA4t", "Identit\xC3\xA0",
                                "Identidad"}},
            {"field_objective", {"Objective", "Objectif", "Ziel", "Obiettivo", "Objetivo"}},
            {"field_iteration", {"Iteration", "It\xC3\xA9ration", "Iteration", "Iterazione", "Iteraci\xC3\xB3n"}},
            {"field_students", {"Students", "\xC3\x89l\xC3\xA8ves", "Sch\xC3\xBCler", "Allievi", "Alumnos"}},
            {"field_architecture", {"Architecture", "Architecture", "Architektur", "Architettura", "Arquitectura"}},
            {"field_documents", {"Documents", "Documents", "Dokumente", "Documenti", "Documentos"}},
            {"field_share", {"Share received", "Part re\xC3\xA7ue", "Erhaltener Anteil", "Parte ricevuta",
                          "Parte recibida"}},
            {"field_frozen", {"Policy frozen", "Politique fig\xC3\xA9" "e", "Richtlinie eingefroren",
                           "Politica congelata", "Pol\xC3\xADtica congelada"}},
            {"field_last_error", {"Last error", "Derni\xC3\xA8re erreur", "Letzter Fehler", "Ultimo errore",
                               "\xC3\x9Altimo error"}},
            {"compute_state", {"Computation", "Calcul", "Berechnung", "Calcolo", "C\xC3\xA1lculo"}},
            {"readings", {"Processor", "Processeur", "Prozessor", "Processore", "Procesador"}},
            {"enable", {"Turn on", "Activer", "Einschalten", "Attiva", "Activar"}},
            {"disable", {"Turn off", "D\xC3\xA9sactiver", "Ausschalten", "Disattiva", "Desactivar"}},
            {"selftest", {"Check the confinement", "V\xC3\xA9rifier le confinement", "Isolierung pr\xC3\xBC" "fen",
                          "Verifica l'isolamento", "Comprobar el aislamiento"}},
            {"no_service", {"The service AlbireoTraining does not answer.",
                            "Le service AlbireoTraining ne r\xC3\xA9pond pas.",
                            "Der Dienst AlbireoTraining antwortet nicht.",
                            "Il servizio AlbireoTraining non risponde.",
                            "El servicio AlbireoTraining no responde."}},
            {"tip_absent", {"The service does not answer", "Le service ne r\xC3\xA9pond pas",
                "Der Dienst antwortet nicht", "Il servizio non risponde", "El servicio no responde"}},
            {"tip_waiting", {"Waits for the computer to rest", "Attend que l'ordinateur se repose",
                "Wartet, bis der Computer ruht", "Attende che il computer sia a riposo",
                "Espera a que el equipo descanse"}},
            {"tip_master", {"Leads its session", "M\xC3\xA8ne sa session", "Leitet seine Sitzung",
                "Guida la sua sessione", "Dirige su sesi\xC3\xB3n"}},
            {"updated_title", {"Albireo-Training is up to date", "Albireo-Training est \xC3\xA0 jour",
                "Albireo-Training ist aktuell", "Albireo-Training \xC3\xA8 aggiornato",
                "Albireo-Training est\xC3\xA1 actualizado"}},
            {"updated_text", {"Version {o} gave way to version {v}.",
                "La version {o} a laiss\xC3\xA9 place \xC3\xA0 la version {v}.",
                "Version {o} wurde durch Version {v} ersetzt.",
                "La versione {o} ha lasciato il posto alla versione {v}.",
                "La versi\xC3\xB3n {o} dio paso a la versi\xC3\xB3n {v}."}},
            {"name_form", {"A name holds 64 bytes at most, without tabulation or line break.",
                "Un nom tient en 64 octets au plus, sans tabulation ni retour \xC3\xA0 la ligne.",
                "Ein Name umfasst h\xC3\xB6" "chstens 64 Bytes, ohne Tabulator und Zeilenumbruch.",
                "Un nome occupa al massimo 64 byte, senza tabulazioni n\xC3\xA9 a capo.",
                "Un nombre ocupa 64 bytes como m\xC3\xA1ximo, sin tabulaci\xC3\xB3n ni salto de l\xC3\xADnea."}},
            {"assign_first", {"The first 64 computers waiting are assigned; the next ones on a second click.",
                "Les 64 premiers postes en attente sont affect\xC3\xA9s ; les suivants au clic suivant.",
                "Die ersten 64 wartenden Rechner werden zugewiesen, die n\xC3\xA4" "chsten beim "
                "n\xC3\xA4" "chsten Klick.",
                "Vengono assegnati i primi 64 computer in attesa; i successivi al clic seguente.",
                "Se asignan los 64 primeros equipos en espera; los siguientes con el siguiente clic."}},
            {"same_name", {"name shared", "nom partag\xC3\xA9", "Name doppelt", "nome condiviso",
                "nombre compartido"}},
            {"update_ready", {"Version {v} ready, installed automatically",
                "Version {v} pr\xC3\xAAte, install\xC3\xA9" "e automatiquement",
                "Version {v} bereit, wird automatisch installiert",
                "Versione {v} pronta, installata automaticamente",
                "Versi\xC3\xB3n {v} lista, se instala autom\xC3\xA1ticamente"}},
            {"update_ready_menu", {"Version {v} ready, to install from the menu of the icon",
                "Version {v} pr\xC3\xAAte, \xC3\xA0 installer depuis le menu de l'ic\xC3\xB4ne",
                "Version {v} bereit, \xC3\xBC" "ber das Men\xC3\xBC des Symbols zu installieren",
                "Versione {v} pronta, da installare dal menu dell'icona",
                "Versi\xC3\xB3n {v} lista, para instalar desde el men\xC3\xBA del icono"}},
            {"install_update", {"Install version {v} and restart (a few minutes)",
                "Installer la version {v} et red\xC3\xA9marrer (quelques minutes)",
                "Version {v} installieren und neu starten (einige Minuten)",
                "Installa la versione {v} e riavvia (alcuni minuti)",
                "Instalar la versi\xC3\xB3n {v} y reiniciar (unos minutos)"}},
            {"check_updates", {"Check for updates", "Rechercher des mises \xC3\xA0 jour",
                "Nach Aktualisierungen suchen", "Cerca aggiornamenti", "Buscar actualizaciones"}},
            {"check_checking", {"Checking for updates", "Recherche en cours", "Suche l\xC3\xA4uft",
                "Ricerca in corso", "B\xC3\xBAsqueda en curso"}},
            {"check_unreachable", {"Website unreachable", "Site Web injoignable", "Website nicht erreichbar",
                "Sito web irraggiungibile", "Sitio web inaccesible"}},
            {"check_not_published", {"Update not online yet", "Mise \xC3\xA0 jour pas encore en ligne",
                "Aktualisierung noch nicht online", "Aggiornamento non ancora online",
                "Actualizaci\xC3\xB3n a\xC3\xBAn no publicada"}},
            {"check_failed", {"Check for updates failed", "\xC3\x89" "chec de la recherche de mises \xC3\xA0 jour",
                "Suche nach Aktualisierungen fehlgeschlagen", "Ricerca degli aggiornamenti non riuscita",
                "Error en la b\xC3\xBAsqueda de actualizaciones"}},
            {"check_download", {"Download of the update failed",
                "\xC3\x89" "chec du t\xC3\xA9l\xC3\xA9" "chargement de la mise \xC3\xA0 jour",
                "Download der Aktualisierung fehlgeschlagen", "Download dell'aggiornamento non riuscito",
                "Error al descargar la actualizaci\xC3\xB3n"}},
            {"check_metered", {"Metered connection: the download waits",
                "Connexion factur\xC3\xA9" "e \xC3\xA0 l'usage : t\xC3\xA9l\xC3\xA9" "chargement diff\xC3\xA9r\xC3\xA9",
                "Getaktete Verbindung: der Download wartet", "Connessione a consumo: download rinviato",
                "Conexi\xC3\xB3n de uso medido: la descarga espera"}},
            {"download_metered", {"Download version {v} now (metered connection)",
                "T\xC3\xA9l\xC3\xA9" "charger la version {v} maintenant "
                "(connexion factur\xC3\xA9" "e \xC3\xA0 l'usage)",
                "Version {v} jetzt herunterladen (getaktete Verbindung)",
                "Scarica ora la versione {v} (connessione a consumo)",
                "Descargar ahora la versi\xC3\xB3n {v} (conexi\xC3\xB3n de uso medido)"}},
            {"check_waits_for_albireo", {"Update waits for a newer Albireo",
                "La mise \xC3\xA0 jour attend un Albireo plus r\xC3\xA9" "cent",
                "Die Aktualisierung wartet auf ein neueres Albireo",
                "L'aggiornamento attende un Albireo pi\xC3\xB9 recente",
                "La actualizaci\xC3\xB3n espera un Albireo m\xC3\xA1s reciente"}},
            {"tip_installing", {"Installing version {v}: {s}", "Installation de la version {v} : {s}",
                "Installation der Version {v}: {s}", "Installazione della versione {v}: {s}",
                "Instalaci\xC3\xB3n de la versi\xC3\xB3n {v}: {s}"}},
            {"install_step_stop", {"stop of the service", "arr\xC3\xAAt du service", "Beenden des Dienstes",
                "arresto del servizio", "detenci\xC3\xB3n del servicio"}},
            {"install_step_copy", {"copy of the programs", "copie des programmes", "Kopieren der Programme",
                "copia dei programmi", "copia de los programas"}},
            {"install_step_configure", {"configuration", "configuration", "Konfiguration", "configurazione",
                "configuraci\xC3\xB3n"}},
            {"install_step_start", {"start of the service", "d\xC3\xA9marrage du service", "Start des Dienstes",
                "avvio del servizio", "inicio del servicio"}},
            {"update_installing", {"Version {v} is being installed", "La version {v} s'installe",
                "Version {v} wird installiert", "La versione {v} \xC3\xA8 in installazione",
                "La versi\xC3\xB3n {v} se est\xC3\xA1 instalando"}},
            {"student_gone", {"The service no longer lists this computer; choose it again in the list of the window.",
                "Le service ne liste plus ce poste ; choisissez-le de nouveau dans la liste de la fen\xC3\xAAtre.",
                "Der Dienst f\xC3\xBChrt diesen Rechner nicht mehr auf; w\xC3\xA4hlen Sie ihn erneut in der Liste "
                "des Fensters.",
                "Il servizio non elenca pi\xC3\xB9 questo computer; sceglilo di nuovo nella lista della finestra.",
                "El servicio ya no muestra este equipo; el\xC3\xADjalo de nuevo en la lista de la ventana."}},
            {"apply_update", {"Install the update that is ready", "Installer la mise \xC3\xA0 jour pr\xC3\xAAte",
                "Die bereite Aktualisierung installieren", "Installa l'aggiornamento pronto",
                "Instalar la actualizaci\xC3\xB3n lista"}},
            {"download_update", {"Download the update over the metered connection",
                "T\xC3\xA9l\xC3\xA9" "charger la mise \xC3\xA0 jour par la connexion "
                "factur\xC3\xA9" "e \xC3\xA0 l'usage",
                "Die Aktualisierung \xC3\xBC" "ber die getaktete Verbindung herunterladen",
                "Scarica l'aggiornamento tramite la connessione a consumo",
                "Descargar la actualizaci\xC3\xB3n por la conexi\xC3\xB3n de uso medido"}},
            {"group_protection", {"What this computer gives of its documents",
                "Ce que cet ordinateur donne de ses documents", "Was dieser Computer von seinen Dokumenten gibt",
                "Cosa d\xC3\xA0 questo computer dei suoi documenti", "Lo que este equipo da de sus documentos"}},
            {"local_documents", {"Train on its documents", "Apprendre sur ses documents",
                "Mit seinen Dokumenten lernen", "Imparare sui suoi documenti", "Aprender con sus documentos"}},
            {"local_documents_hint", {"Off, this computer trains only on the data a master brings.",
                "D\xC3\xA9sactiv\xC3\xA9, cet ordinateur n'apprend que sur les donn\xC3\xA9" "es qu'apporte un "
                "ma\xC3\xAEtre.",
                "Aus: Dieser Computer lernt nur mit den Daten, die ein Meister bringt.",
                "Disattivato, questo computer impara solo sui dati che porta un maestro.",
                "Desactivado, este equipo solo aprende con los datos que aporta un maestro."}},
            {"protection", {"Protection of its documents", "Protection de ses documents", "Schutz seiner Dokumente",
                "Protezione dei suoi documenti", "Protecci\xC3\xB3n de sus documentos"}},
            {"protection_hint", {
                "Noisy updates say less about the documents; each level holds about forty iterations of a session, "
                "and the stronger it is, the more computers a session needs to learn from them.",
                "Des mises \xC3\xA0 jour bruit\xC3\xA9" "es en disent moins sur les documents ; chaque niveau tient "
                "une quarantaine d'it\xC3\xA9rations d'une session, et plus il est fort, plus une session a besoin "
                "de postes pour en apprendre.",
                "Verrauschte Aktualisierungen verraten weniger \xC3\xBC" "ber die Dokumente; jede Stufe reicht "
                "f\xC3\xBCr etwa vierzig Iterationen einer Sitzung, und je st\xC3\xA4rker sie ist, desto mehr Rechner "
                "braucht eine Sitzung, um daraus zu lernen.",
                "Aggiornamenti rumorosi dicono meno dei documenti; ogni livello regge circa quaranta iterazioni di "
                "una sessione, e pi\xC3\xB9 \xC3\xA8 forte, pi\xC3\xB9 computer servono a una sessione per imparare.",
                "Las actualizaciones con ruido dicen menos de los documentos; cada nivel aguanta unas cuarenta "
                "iteraciones de una sesi\xC3\xB3n y, cuanto m\xC3\xA1s fuerte, m\xC3\xA1s equipos necesita una "
                "sesi\xC3\xB3n para aprender de ellas."}},
            {"protection_0", {"None: a session of trust, exact updates",
                "Aucune : session de confiance, mises \xC3\xA0 jour exactes",
                "Keiner: Sitzung des Vertrauens, genaue Aktualisierungen",
                "Nessuna: sessione di fiducia, aggiornamenti esatti",
                "Ninguna: sesi\xC3\xB3n de confianza, actualizaciones exactas"}},
            {"protection_1", {"Standard: noisy updates, budget 10, about forty iterations",
                "Standard : mises \xC3\xA0 jour bruit\xC3\xA9" "es, budget 10, une quarantaine d'it\xC3\xA9rations",
                "Standard: verrauschte Aktualisierungen, Budget 10, etwa vierzig Iterationen",
                "Standard: aggiornamenti rumorosi, budget 10, circa quaranta iterazioni",
                "Est\xC3\xA1ndar: actualizaciones con ruido, presupuesto 10, unas cuarenta iteraciones"}},
            {"protection_2", {"Strong: noisier updates, budget 4, for sessions of many computers",
                "Renforc\xC3\xA9" "e : mises \xC3\xA0 jour plus bruit\xC3\xA9" "es, budget 4, pour des sessions de "
                "nombreux postes",
                "Stark: st\xC3\xA4rker verrauscht, Budget 4, f\xC3\xBCr Sitzungen vieler Rechner",
                "Forte: aggiornamenti pi\xC3\xB9 rumorosi, budget 4, per sessioni di molti computer",
                "Reforzada: actualizaciones con m\xC3\xA1s ruido, presupuesto 4, para sesiones de muchos equipos"}},
            {"protection_3", {"Maximum: very noisy updates, budget 1, for sessions of very many computers",
                "Maximale : mises \xC3\xA0 jour tr\xC3\xA8s bruit\xC3\xA9" "es, budget 1, pour des sessions de "
                "tr\xC3\xA8s nombreux postes",
                "Maximal: sehr verrauscht, Budget 1, f\xC3\xBCr Sitzungen sehr vieler Rechner",
                "Massima: aggiornamenti molto rumorosi, budget 1, per sessioni di moltissimi computer",
                "M\xC3\xA1xima: actualizaciones con mucho ruido, presupuesto 1, para sesiones de much\xC3\xADsimos "
                "equipos"}},
            {"protection_own", {"Own values: noise {n}, budget {e}", "Valeurs propres : bruit {n}, budget {e}",
                "Eigene Werte: Rauschen {n}, Budget {e}", "Valori propri: rumore {n}, budget {e}",
                "Valores propios: ruido {n}, presupuesto {e}"}},
            {"update_error", {"Updates", "Mises \xC3\xA0 jour", "Aktualisierungen", "Aggiornamenti",
                "Actualizaciones"}},
            {"base_model", {"Model of Albireo to adapt", "Mod\xC3\xA8le d'Albireo \xC3\xA0 adapter",
                "Anzupassendes Modell von Albireo", "Modello di Albireo da adattare",
                "Modelo de Albireo que adaptar"}},
            {"base_model_hint", {
                "Its adapters train on the data of the session, each student holding the same model in its "
                "Albireo.",
                "Ses adaptateurs s'entra\xC3\xAEnent sur les donn\xC3\xA9" "es de la session, chaque "
                "\xC3\xA9l\xC3\xA8ve tenant le m\xC3\xAAme mod\xC3\xA8le dans son Albireo.",
                "Seine Adapter lernen auf den Daten der Sitzung, jeder Sch\xC3\xBCler mit demselben Modell in seinem "
                "Albireo.",
                "I suoi adattatori si addestrano sui dati della sessione, ogni allievo con lo stesso modello nel "
                "proprio Albireo.",
                "Sus adaptadores se entrenan con los datos de la sesi\xC3\xB3n, cada alumno con el mismo modelo en su "
                "Albireo."}},
            {"adapter_rank", {"Rank of the adapters", "Rang des adaptateurs", "Rang der Adapter",
                "Rango degli adattatori", "Rango de los adaptadores"}},
            {"adapter_rank_hint", {"From 1 to 256; a higher rank learns more and weighs more in each round.",
                "De 1 \xC3\xA0 256 ; un rang plus \xC3\xA9lev\xC3\xA9 apprend davantage et p\xC3\xA8se plus dans "
                "chaque tour.",
                "Von 1 bis 256; ein h\xC3\xB6herer Rang lernt mehr und wiegt in jeder Runde mehr.",
                "Da 1 a 256; un rango pi\xC3\xB9 alto impara di pi\xC3\xB9 e pesa di pi\xC3\xB9 in ogni turno.",
                "De 1 a 256; un rango m\xC3\xA1s alto aprende m\xC3\xA1s y pesa m\xC3\xA1s en cada turno."}},
            {"adapter_exact", {"Exact aggregation of the adapters", "Agr\xC3\xA9gation exacte des adaptateurs",
                "Exakte Aggregation der Adapter", "Aggregazione esatta degli adattatori",
                "Agregaci\xC3\xB3n exacta de los adaptadores"}},
            {"adapter_exact_hint", {
                "The rounds train one of the two factors of each adapter in turn, the other the same for every "
                "student, so that the session combines the adapters of the students without cross terms and each "
                "round sends one factor.",
                "Les tours entra\xC3\xAEnent tour \xC3\xA0 tour l'un des deux facteurs de chaque adaptateur, "
                "l'autre restant commun \xC3\xA0 tous les \xC3\xA9l\xC3\xA8ves, si bien que la session combine "
                "leurs adaptateurs sans termes crois\xC3\xA9s et que chaque tour envoie un seul facteur.",
                "Die Runden trainieren abwechselnd einen der beiden Faktoren jedes Adapters, der andere bleibt f"
                "\xC3\xBCr alle Sch\xC3\xBCler gleich, sodass die Sitzung ihre Adapter ohne Kreuzterme kombiniert "
                "und jede Runde nur einen Faktor sendet.",
                "I turni addestrano a turno uno dei due fattori di ogni adattatore, l'altro uguale per tutti gli "
                "allievi, cos\xC3\xAC la sessione combina i loro adattatori senza termini incrociati e ogni turno "
                "invia un solo fattore.",
                "Los turnos entrenan por turnos uno de los dos factores de cada adaptador, el otro igual para todos "
                "los alumnos, de modo que la sesi\xC3\xB3n combina sus adaptadores sin t\xC3\xA9rminos cruzados y "
                "cada turno env\xC3\xAD" "a un solo factor."}},
            {"teacher_pick", {"Add a teacher", "Ajouter un enseignant", "Lehrer hinzuf\xC3\xBCgen",
                "Aggiungi un insegnante", "A\xC3\xB1" "adir un profesor"}},
            {"teacher_pick_hint", {
                "The generative models of Albireo; the one chosen joins the teachers, and Albireo downloads it "
                "when it does not hold it.",
                "Les mod\xC3\xA8les g\xC3\xA9n\xC3\xA9ratifs d'Albireo ; celui choisi rejoint les enseignants, et "
                "Albireo le t\xC3\xA9l\xC3\xA9" "charge s'il ne le d\xC3\xA9tient pas.",
                "Die generativen Modelle von Albireo; das gew\xC3\xA4hlte kommt zu den Lehrern, und Albireo "
                "l\xC3\xA4" "dt es herunter, wenn es fehlt.",
                "I modelli generativi di Albireo; quello scelto si aggiunge agli insegnanti, e Albireo lo scarica se "
                "non lo ha.",
                "Los modelos generativos de Albireo; el elegido se une a los profesores, y Albireo lo descarga si no "
                "lo tiene."}},
            {"pick_base_model", {"Choose the model of Albireo whose adapters the session trains.",
                "Choisissez le mod\xC3\xA8le d'Albireo dont la session entra\xC3\xAEne les adaptateurs.",
                "W\xC3\xA4hlen Sie das Modell von Albireo, dessen Adapter die Sitzung trainiert.",
                "Scegli il modello di Albireo di cui la sessione addestra gli adattatori.",
                "Elija el modelo de Albireo cuyos adaptadores entrena la sesi\xC3\xB3n."}},
            {"say_preparing", {
                "{t}: the session waits for the relay to take it.",
                "{t} : la session attend que le relais la prenne.",
                "{t}: Die Sitzung wartet, bis das Relais sie annimmt.",
                "{t}: la sessione attende che il relay la prenda.",
                "{t}: la sesi\xC3\xB3n espera a que el rel\xC3\xA9 la tome."}},
            {"say_running", {"{t}: iteration {r} of {n}.", "{t} : it\xC3\xA9ration {r} sur {n}.",
                "{t}: Iteration {r} von {n}.", "{t}: iterazione {r} su {n}.", "{t}: iteraci\xC3\xB3n {r} de {n}."}},
            {"say_paused", {
                "{t}: paused after iteration {r} of {n}.",
                "{t} : en pause apr\xC3\xA8s l'it\xC3\xA9ration {r} sur {n}.",
                "{t}: pausiert nach Iteration {r} von {n}.",
                "{t}: in pausa dopo l'iterazione {r} su {n}.",
                "{t}: en pausa tras la iteraci\xC3\xB3n {r} de {n}."}},
            {"say_ended", {
                "{t}: ended after {r} iterations, {e}.",
                "{t} : termin\xC3\xA9" "e apr\xC3\xA8s {r} it\xC3\xA9rations, {e}.",
                "{t}: beendet nach {r} Iterationen, {e}.",
                "{t}: terminata dopo {r} iterazioni, {e}.",
                "{t}: terminada tras {r} iteraciones, {e}."}},
            {"say_people", {
                "Students assigned: {m}; computers waiting: {p}.",
                "\xC3\x89l\xC3\xA8ves affect\xC3\xA9s : {m} ; postes en attente : {p}.",
                "Zugewiesene Sch\xC3\xBCler: {m}; wartende Rechner: {p}.",
                "Studenti assegnati: {m}; computer in attesa: {p}.",
                "Alumnos asignados: {m}; equipos en espera: {p}."}},
            {"say_adapters", {
                "Adapters of rank {k} on the model {b} of Albireo.",
                "Adaptateurs de rang {k} sur le mod\xC3\xA8le {b} d'Albireo.",
                "Adapter vom Rang {k} auf dem Modell {b} von Albireo.",
                "Adattatori di rango {k} sul modello {b} di Albireo.",
                "Adaptadores de rango {k} sobre el modelo {b} de Albireo."}},
            {"say_student_adapters", {
                "It trains adapters of the model {b} of its Albireo.",
                "Il entra\xC3\xAEne des adaptateurs du mod\xC3\xA8le {b} de son Albireo.",
                "Er trainiert Adapter des Modells {b} seines Albireo.",
                "Addestra adattatori del modello {b} del suo Albireo.",
                "Entrena adaptadores del modelo {b} de su Albireo."}},
            {"say_last_loss", {"Last validated loss: {l}.", "Derni\xC3\xA8re perte valid\xC3\xA9" "e : {l}.",
                "Letzter best\xC3\xA4tigter Verlust: {l}.", "Ultima perdita convalidata: {l}.",
                "\xC3\x9Altima p\xC3\xA9rdida validada: {l}."}},
            {"say_trouble", {"Last difficulty: {e}", "Derni\xC3\xA8re difficult\xC3\xA9 : {e}",
                "Letzte Schwierigkeit: {e}", "Ultima difficolt\xC3\xA0: {e}", "\xC3\x9Altima dificultad: {e}"}},
            {"say_joined", {
                "Joined \"{t}\": the request leaves once the corpus of this computer holds documents.",
                "\xC2\xAB {t} \xC2\xBB rejointe : la demande part d\xC3\xA8s que le corpus de ce poste tient "
                "des documents.",
                "\"{t}\" beigetreten: Die Anfrage geht ab, sobald der Korpus dieses Rechners Dokumente "
                "enth\xC3\xA4lt.",
                "\"{t}\" raggiunta: la richiesta parte appena il corpus di questo computer contiene documenti.",
                "\"{t}\" unida: la solicitud sale en cuanto el corpus de este equipo contiene documentos."}},
            {"say_waiting", {
                "Request sent to \"{t}\": its master assigns this computer.",
                "Demande envoy\xC3\xA9" "e \xC3\xA0 \xC2\xAB {t} \xC2\xBB : son ma\xC3\xAEtre affecte ce poste.",
                "Anfrage an \"{t}\" gesendet: Ihr Meister weist diesen Rechner zu.",
                "Richiesta inviata a \"{t}\": il suo maestro assegna questo computer.",
                "Solicitud enviada a \"{t}\": su maestro asigna este equipo."}},
            {"say_member", {
                "Member of \"{t}\": iteration {r}; documents of its corpus: {d}.",
                "Membre de \xC2\xAB {t} \xC2\xBB : it\xC3\xA9ration {r} ; documents de son corpus : {d}.",
                "Mitglied von \"{t}\": Iteration {r}; Dokumente des Korpus: {d}.",
                "Membro di \"{t}\": iterazione {r}; documenti del suo corpus: {d}.",
                "Miembro de \"{t}\": iteraci\xC3\xB3n {r}; documentos de su corpus: {d}."}},
            {"say_leaving", {
                "Leaving \"{t}\": what it computed leaves first, then its data goes.",
                "D\xC3\xA9part de \xC2\xAB {t} \xC2\xBB : ce qu'il a calcul\xC3\xA9 part d'abord, puis ses "
                "donn\xC3\xA9" "es s'effacent.",
                "Verl\xC3\xA4sst \"{t}\": Was er berechnet hat, geht zuerst, dann werden seine Daten "
                "gel\xC3\xB6scht.",
                "Uscita da \"{t}\": ci\xC3\xB2 che ha calcolato parte per primo, poi i suoi dati si cancellano.",
                "Salida de \"{t}\": lo calculado sale primero, luego se borran sus datos."}},
            {"say_last", {"Last subscription: \"{t}\", {e}.", "Dernier abonnement : \xC2\xAB {t} \xC2\xBB, {e}.",
                "Letztes Abonnement: \"{t}\", {e}.", "Ultimo abbonamento: \"{t}\", {e}.",
                "\xC3\x9Altima suscripci\xC3\xB3n: \"{t}\", {e}."}},
            {"say_computer", {
                "For its master this computer is {n}, fingerprint {f}.",
                "Pour son ma\xC3\xAEtre, ce poste est {n}, empreinte {f}.",
                "F\xC3\xBCr seinen Meister ist dieser Rechner {n}, Fingerabdruck {f}.",
                "Per il suo maestro questo computer \xC3\xA8 {n}, impronta {f}.",
                "Para su maestro este equipo es {n}, huella {f}."}},
            {"say_on_its_own", {"It takes part on its own: {l}", "Il participe de lui-m\xC3\xAAme : {l}",
                "Er nimmt selbst\xC3\xA4ndig teil: {l}", "Partecipa da s\xC3\xA9: {l}",
                "Participa por s\xC3\xAD mismo: {l}"}},
            {"say_on_its_own_alone", {"It takes part on its own.", "Il participe de lui-m\xC3\xAAme.",
                "Er nimmt selbst\xC3\xA4ndig teil.", "Partecipa da s\xC3\xA9.", "Participa por s\xC3\xAD mismo."}},
            {"say_asked_only", {
                "It joins a session when its administrator asks it to.",
                "Il rejoint une session quand son administrateur le lui demande.",
                "Er tritt einer Sitzung bei, wenn sein Administrator es verlangt.",
                "Si unisce a una sessione quando il suo amministratore lo chiede.",
                "Se une a una sesi\xC3\xB3n cuando su administrador lo pide."}},
            {"end_objective_reached", {"its objective reached", "objectif atteint", "Ziel erreicht",
                "obiettivo raggiunto", "objetivo alcanzado"}},
            {"end_excluded", {"excluded by its master", "exclu par son ma\xC3\xAEtre",
                "von seinem Meister ausgeschlossen", "escluso dal suo maestro", "excluido por su maestro"}},
            {"end_master_stopped", {"stopped by its master", "sur arr\xC3\xAAt de son ma\xC3\xAEtre",
                "von seinem Meister beendet", "per arresto del suo maestro", "por orden de su maestro"}},
            {"end_student_left", {"left by this computer", "sur d\xC3\xA9part de ce poste",
                "von diesem Rechner verlassen", "per uscita di questo computer", "por salida de este equipo"}},
            {"end_moved", {"moved by its master to another schema",
                "d\xC3\xA9plac\xC3\xA9 par son ma\xC3\xAEtre vers un autre sch\xC3\xA9ma",
                "von seinem Meister in ein anderes Schema verschoben",
                "spostato dal suo maestro in un altro schema", "trasladado por su maestro a otro esquema"}},
            {"end_inactive", {"let go by its master for its absences, free to join again a day later",
                "retir\xC3\xA9 par son ma\xC3\xAEtre pour ses absences, libre de revenir un jour plus tard",
                "von seinem Meister wegen seiner Abwesenheiten entlassen, nach einem Tag frei, wieder beizutreten",
                "congedato dal suo maestro per le sue assenze, libero di rientrare dopo un giorno",
                "retirado por su maestro por sus ausencias, libre de volver un d\xC3\xAD" "a despu\xC3\xA9s"}},
            {"end_harmful_updates", {"excluded by its master for its updates",
                "exclu par son ma\xC3\xAEtre pour ses mises \xC3\xA0 jour",
                "von seinem Meister wegen seiner Aktualisierungen ausgeschlossen",
                "escluso dal suo maestro per i suoi aggiornamenti", "excluido por su maestro por sus actualizaciones"}},
            {"end_policy_changed", {"left by the policy of this computer", "sur la politique de ce poste",
                "durch die Richtlinie dieses Rechners verlassen", "per la politica di questo computer",
                "por la pol\xC3\xADtica de este equipo"}},
            {"end_privacy_budget", {
                "its protected participation used up",
                "participation prot\xC3\xA9g\xC3\xA9" "e \xC3\xA9puis\xC3\xA9" "e",
                "gesch\xC3\xBCtzte Teilnahme aufgebraucht",
                "partecipazione protetta esaurita",
                "participaci\xC3\xB3n protegida agotada"}},
            {"end_converged", {"the model no longer improves", "le mod\xC3\xA8le ne progresse plus",
                "das Modell verbessert sich nicht mehr", "il modello non migliora pi\xC3\xB9",
                "el modelo ya no mejora"}},
            {"end_time_limit", {"its time limit reached", "dur\xC3\xA9" "e \xC3\xA9" "coul\xC3\xA9" "e",
                "Dauer abgelaufen",
                "durata scaduta", "duraci\xC3\xB3n agotada"}},
            {"computing", {"Computing", "Calcul en cours", "Berechnung l\xC3\xA4uft", "Calcolo in corso",
                           "Calculando"}},
            {"paused", {"Paused", "En pause", "Pausiert", "In pausa", "En pausa"}},
            {"disabled", {"Turned off", "D\xC3\xA9sactiv\xC3\xA9", "Ausgeschaltet", "Disattivato",
                          "Desactivado"}},
            {"waiting", {"Waiting for every condition to hold", "En attente de toutes les conditions",
                         "Warten, bis alle Bedingungen erf\xC3\xBCllt sind", "In attesa di tutte le condizioni",
                         "Esperando que se cumplan todas las condiciones"}},
            {"reasons", {"Reasons", "Raisons", "Gr\xC3\xBCnde", "Motivi", "Motivos"}},
            {"user_active", {"Activity of a user", "Activit\xC3\xA9 d'un utilisateur",
                             "Aktivit\xC3\xA4t eines Benutzers",
                             "Attivit\xC3\xA0 di un utente", "Actividad de un usuario"}},
            {"gpu_active", {"Other programs use the graphics card", "D'autres programmes occupent la carte graphique",
                            "Andere Programme nutzen die Grafikkarte", "Altri programmi usano la scheda grafica",
                            "Otros programas usan la tarjeta gr\xC3\xA1" "fica"}},
            {"other_gpu_use", {"Graphics card used by other programs",
                               "Carte graphique occup\xC3\xA9" "e par d'autres programmes",
                               "Von anderen Programmen genutzte Grafikkarte", "Scheda grafica usata da altri programmi",
                               "Tarjeta gr\xC3\xA1" "fica usada por otros programas"}},
            {"busy_display", {"Full screen or presentation", "Plein \xC3\xA9" "cran ou pr\xC3\xA9sentation",
                              "Vollbild oder Pr\xC3\xA4sentation", "Schermo intero o presentazione",
                              "Pantalla completa o presentaci\xC3\xB3n"}},
            {"on_battery", {"On battery", "Sur batterie", "Akkubetrieb", "A batteria", "Con bater\xC3\xAD" "a"}},
            {"battery_saver", {"Battery saver", "\xC3\x89" "conomiseur de batterie", "Energiesparmodus",
                               "Risparmio batteria", "Ahorro de bater\xC3\xAD" "a"}},
            {"albireo_busy", {"Albireo is answering", "Albireo r\xC3\xA9pond", "Albireo antwortet",
                              "Albireo sta rispondendo", "Albireo est\xC3\xA1 respondiendo"}},
            {"other_programs", {"Other programs use the processor", "D'autres programmes occupent le processeur",
                                "Andere Programme nutzen den Prozessor", "Altri programmi usano il processore",
                                "Otros programas usan el procesador"}},
            {"memory", {"Memory is short", "M\xC3\xA9moire insuffisante", "Zu wenig Arbeitsspeicher",
                        "Memoria insufficiente", "Memoria insuficiente"}},
            {"gpu_heat", {"Graphics card near its limit", "Carte graphique proche de sa limite",
                          "Grafikkarte nahe ihrer Grenze", "Scheda grafica vicina al limite",
                          "Tarjeta gr\xC3\xA1" "fica cerca de su l\xC3\xADmite"}},
            {"cpu_heat", {"Processor too hot", "Processeur trop chaud", "Prozessor zu hei\xC3\x9F",
                          "Processore troppo caldo", "Procesador demasiado caliente"}},
            {"rest", {"Rest after a long computation", "Repos apr\xC3\xA8s un long calcul",
                      "Pause nach langer Berechnung", "Riposo dopo un lungo calcolo",
                      "Descanso tras un c\xC3\xA1lculo largo"}},
            {"disk_reserve", {"Disk reserve reached", "R\xC3\xA9serve du disque atteinte",
                              "Datentr\xC3\xA4gerreserve erreicht", "Riserva del disco raggiunta",
                              "Reserva del disco alcanzada"}},
            {"schedule", {"Outside the schedule", "Hors des plages horaires", "Au\xC3\x9F" "erhalb der Zeitfenster",
                          "Fuori dalle fasce orarie", "Fuera del horario"}},
            {"cap", {"Processor cap", "Plafond du processeur", "Prozessorgrenze", "Limite del processore",
                     "L\xC3\xADmite del procesador"}},
            {"folder", {"Folder", "Dossier", "Ordner", "Cartella", "Carpeta"}},
            {"budget", {"Budget", "Budget", "Budget", "Budget", "Presupuesto"}},
            {"reserve", {"Free space kept", "Espace libre r\xC3\xA9serv\xC3\xA9", "Freier Speicher als Reserve",
                         "Spazio libero riservato", "Espacio libre reservado"}},
            {"tab_data", {"Data", "Donn\xC3\xA9" "es", "Daten", "Dati", "Datos"}},
            {"included_folders", {"Folders read (;)", "Dossiers lus (;)", "Gelesene Ordner (;)", "Cartelle lette (;)",
                                  "Carpetas le\xC3\xAD" "das (;)"}},
            {"excluded_folders", {"Folders left out (;)", "Dossiers exclus (;)", "Ausgeschlossene Ordner (;)",
                                  "Cartelle escluse (;)", "Carpetas excluidas (;)"}},
            {"import_folder", {"Import folder", "Dossier d'import", "Importordner", "Cartella di importazione",
                               "Carpeta de importaci\xC3\xB3n"}},
            {"max_file_mb", {"Largest file (MB)", "Fichier le plus grand (Mo)", "Gr\xC3\xB6\xC3\x9F" "te Datei (MB)",
                             "File pi\xC3\xB9 grande (MB)", "Archivo m\xC3\xA1s grande (MB)"}},
            {"pseudonymize", {"Fictive values (yes/no)", "Valeurs fictives (oui/non)", "Fiktive Werte (ja/nein)",
                              "Valori fittizi (s\xC3\xAC/no)", "Valores ficticios (s\xC3\xAD/no)"}},
            {"import_pseudonymize", {"Fictive values in the import folder", "Valeurs fictives du dossier d'import",
                                     "Fiktive Werte im Importordner", "Valori fittizi della cartella di importazione",
                                     "Valores ficticios de la carpeta de importaci\xC3\xB3n"}},
            {"save_policy", {"Save the policy", "Enregistrer la politique", "Richtlinie speichern", "Salva la politica",
                             "Guardar la pol\xC3\xADtica"}},
            {"installation", {"Installation of this computer as master (for the grant)",
                              "Installation de ce poste comme ma\xC3\xAEtre (pour l'autorisation)",
                              "Installation dieses Computers als Master (f\xC3\xBCr die Berechtigung)",
                              "Installazione di questo computer come master (per l'autorizzazione)",
                              "Instalaci\xC3\xB3n de este equipo como maestro (para la autorizaci\xC3\xB3n)"}},
            {"tab_master", {"Master", "Ma\xC3\xAEtre", "Master", "Master", "Maestro"}},
            {"tab_student", {"Student", "\xC3\x89l\xC3\xA8ve", "Sch\xC3\xBCler", "Studente", "Alumno"}},
            {"tab_observation", {"Observation", "Observation", "Beobachtung", "Osservazione", "Observaci\xC3\xB3n"}},
            {"tab_settings", {"Settings", "R\xC3\xA9glages", "Einstellungen", "Impostazioni", "Ajustes"}},
            {"no_master", {"No session of a master on this computer.",
                           "Aucune session de ma\xC3\xAEtre sur cet ordinateur.",
                           "Keine Master-Sitzung auf diesem Computer.", "Nessuna sessione master su questo computer.",
                           "Ninguna sesi\xC3\xB3n de maestro en este equipo."}},
            {"no_student", {"No subscription on this computer.", "Aucun abonnement sur cet ordinateur.",
                            "Kein Abonnement auf diesem Computer.", "Nessun abbonamento su questo computer.",
                            "Ninguna suscripci\xC3\xB3n en este equipo."}},
            {"roles_off", {"The roles start once the component is turned on.",
                           "Les r\xC3\xB4les d\xC3\xA9marrent une fois le composant activ\xC3\xA9.",
                           "Die Rollen starten, sobald die Komponente eingeschaltet ist.",
                           "I ruoli partono una volta attivato il componente.",
                           "Los roles empiezan una vez activado el componente."}},
            {"title", {"Title", "Titre", "Titel", "Titolo", "T\xC3\xADtulo"}},
            {"rounds", {"Iterations", "It\xC3\xA9rations", "Iterationen", "Iterazioni", "Iteraciones"}},
            {"round_minutes", {"Minutes per iteration", "Minutes par it\xC3\xA9ration", "Minuten pro Iteration",
                               "Minuti per iterazione", "Minutos por iteraci\xC3\xB3n"}},
            {"min_students", {"Students per iteration", "\xC3\x89l\xC3\xA8ves par it\xC3\xA9ration",
                              "Sch\xC3\xBCler pro Iteration", "Studenti per iterazione",
                              "Alumnos por iteraci\xC3\xB3n"}},
            {"secure_aggregation", {"Secure aggregation", "Agr\xC3\xA9gation s\xC3\xA9" "curis\xC3\xA9" "e",
                "Sichere Aggregation", "Aggregazione sicura", "Agregaci\xC3\xB3n segura"}},
            {"secure_aggregation_hint", {
                "The master reads only the sum of the updates of each iteration, as long as its students follow the "
                "protocol, in a session on the documents of the students, those who write their examples on them "
                "included, three of them an iteration at least; a computer of maximum protection does not join it.",
                "Le ma\xC3\xAEtre ne lit que la somme des mises \xC3\xA0 jour de chaque it\xC3\xA9ration, tant que "
                "ses \xC3\xA9l\xC3\xA8ves suivent le protocole, dans une session sur les documents des "
                "\xC3\xA9l\xC3\xA8ves, ceux qui y \xC3\xA9" "crivent leurs exemples compris, trois au moins par "
                "it\xC3\xA9ration ; un poste en protection maximale ne la rejoint pas.",
                "Der Meister liest nur die Summe der Aktualisierungen jeder Iteration, solange seine Sch\xC3\xBCler "
                "dem Protokoll folgen, in einer Sitzung auf den Dokumenten der Sch\xC3\xBCler, auch derer, die darauf "
                "ihre Beispiele schreiben, mindestens drei pro Iteration; ein Rechner mit maximalem Schutz tritt ihr "
                "nicht bei.",
                "Il maestro legge solo la somma degli aggiornamenti di ogni iterazione, purch\xC3\xA9 i suoi allievi "
                "seguano il protocollo, in una sessione sui documenti degli allievi, compresi quelli che vi scrivono i "
                "loro esempi, almeno tre per iterazione; un computer a protezione massima non vi partecipa.",
                "El maestro solo lee la suma de las actualizaciones de cada iteraci\xC3\xB3n, mientras sus alumnos "
                "sigan el protocolo, en una sesi\xC3\xB3n sobre los documentos de los alumnos, incluidos los que "
                "escriben en ellos sus ejemplos, tres por iteraci\xC3\xB3n como m\xC3\xADnimo; un equipo con "
                "protecci\xC3\xB3n m\xC3\xA1xima no se une a ella."}},
            {"min_contribution", {"Least contribution", "Contribution minimale", "Mindestbeitrag",
                "Contributo minimo", "Contribuci\xC3\xB3n m\xC3\xADnima"}},
            {"min_contribution_hint", {
                "A student whose contribution stays under it, after three iterations that drew it, leaves the "
                "session, turned away for harmful updates, or free to come back a day later when it was only "
                "absent. 0 keeps them all.",
                "Un \xC3\xA9l\xC3\xA8ve dont la contribution reste en dessous, apr\xC3\xA8s trois it\xC3\xA9rations "
                "qui l'ont tir\xC3\xA9, quitte la session, \xC3\xA9" "cart\xC3\xA9 s'il a envoy\xC3\xA9 des mises "
                "\xC3\xA0 jour nuisibles, ou libre de revenir un jour plus tard s'il n'a \xC3\xA9t\xC3\xA9 qu'absent. "
                "0 les garde tous.",
                "Ein Sch\xC3\xBCler, dessen Beitrag nach drei Iterationen, die ihn zogen, darunter bleibt, "
                "verl\xC3\xA4sst die Sitzung, ausgeschlossen bei sch\xC3\xA4" "dlichen Aktualisierungen, oder nach "
                "einem Tag frei zur\xC3\xBC" "ckzukehren, wenn er nur abwesend war. 0 beh\xC3\xA4lt alle.",
                "Un allievo il cui contributo resta al di sotto, dopo tre iterazioni che lo hanno estratto, lascia "
                "la sessione, escluso se ha inviato aggiornamenti dannosi, o libero di rientrare dopo un giorno se "
                "era solo assente. 0 li tiene tutti.",
                "Un alumno cuya contribuci\xC3\xB3n queda por debajo, tras tres iteraciones que lo sortearon, deja "
                "la sesi\xC3\xB3n, excluido si envi\xC3\xB3 actualizaciones da\xC3\xB1inas, o libre de volver un "
                "d\xC3\xAD" "a despu\xC3\xA9s si solo estuvo ausente. 0 los conserva a todos."}},
            {"daily_transfer_mb", {"Daily quota", "Quota quotidien", "Tageskontingent", "Quota giornaliera",
                "Cuota diaria"}},
            {"daily_transfer_mb_hint", {
                "What a subscription sends and receives in a day at most; reached, it waits for the next day. 0: no "
                "bound, 64 MB at least otherwise.",
                "Ce qu'un abonnement envoie et re\xC3\xA7oit au plus en un jour ; atteint, il attend le lendemain. 0 : "
                "aucune limite, 64 Mo au moins sinon.",
                "Was ein Abonnement an einem Tag h\xC3\xB6" "chstens sendet und empf\xC3\xA4ngt; erreicht, wartet es "
                "auf den n\xC3\xA4" "chsten Tag. 0: keine Grenze, sonst mindestens 64 MB.",
                "Ci\xC3\xB2 che un abbonamento invia e riceve al massimo in un giorno; raggiunto, attende il giorno "
                "dopo. 0: nessun limite, altrimenti almeno 64 MB.",
                "Lo que una suscripci\xC3\xB3n env\xC3\xAD" "a y recibe como m\xC3\xA1ximo en un d\xC3\xAD" "a; "
                "alcanzado, espera al d\xC3\xAD" "a siguiente. 0: sin l\xC3\xADmite; si no, 64 MB como "
                "m\xC3\xADnimo."}},
            {"schema", {"Schema", "Sch\xC3\xA9ma", "Schema", "Schema", "Esquema"}},
            {"schema_hint", {
                "The schema of the pool this page shows and acts on; the last entry opens another one.",
                "Le sch\xC3\xA9ma du pool que montre cette page et sur lequel elle agit ; la derni\xC3\xA8re "
                "entr\xC3\xA9" "e en ouvre un autre.",
                "Das Schema des Pools, das diese Seite zeigt und bearbeitet; der letzte Eintrag \xC3\xB6" "ffnet ein "
                "weiteres.",
                "Lo schema del pool che questa pagina mostra e su cui agisce; l'ultima voce ne apre un altro.",
                "El esquema del grupo que muestra esta p\xC3\xA1gina y sobre el que act\xC3\xBA" "a; la \xC3\xBAltima "
                "entrada abre otro."}},
            {"schema_name", {"Name of a new schema", "Nom d'un nouveau sch\xC3\xA9ma", "Name eines neuen Schemas",
                "Nome di un nuovo schema", "Nombre de un nuevo esquema"}},
            {"schema_name_hint", {
                "Given with the entry New schema, beside the default schema of the pool.",
                "Donn\xC3\xA9 avec l'entr\xC3\xA9" "e Nouveau sch\xC3\xA9ma, \xC3\xA0 c\xC3\xB4t\xC3\xA9 du "
                "sch\xC3\xA9ma par d\xC3\xA9" "faut du pool.",
                "Mit dem Eintrag Neues Schema, neben dem Standardschema des Pools.",
                "Con la voce Nuovo schema, accanto allo schema predefinito del pool.",
                "Con la entrada Nuevo esquema, junto al esquema predeterminado del grupo."}},
            {"schema_new", {"New schema", "Nouveau sch\xC3\xA9ma", "Neues Schema", "Nuovo schema", "Nuevo esquema"}},
            {"schema_default", {"default", "par d\xC3\xA9" "faut", "Standard", "predefinito", "predeterminado"}},
            {"schema_version", {"version {n}", "version {n}", "Version {n}", "versione {n}", "versi\xC3\xB3n {n}"}},
            {"schema_destroyed", {"destroyed", "d\xC3\xA9truit", "zerst\xC3\xB6rt", "distrutto", "destruido"}},
            {"schema_pick", {
                "Choose the schema this action applies to in the list of schemas.",
                "Choisissez dans la liste des sch\xC3\xA9mas celui auquel s'applique cette action.",
                "W\xC3\xA4hlen Sie in der Liste der Schemas das Schema, f\xC3\xBCr das diese Aktion gilt.",
                "Scegli nell'elenco degli schemi quello a cui si applica questa azione.",
                "Elija en la lista de esquemas aquel al que se aplica esta acci\xC3\xB3n."}},
            {"schema_pick_new", {
                "The pool has its default schema: choose New schema and give it a name to open another schema.",
                "Le pool a son sch\xC3\xA9ma par d\xC3\xA9" "faut : choisissez Nouveau sch\xC3\xA9ma et donnez-lui un "
                "nom pour en ouvrir un autre.",
                "Der Pool hat sein Standardschema: W\xC3\xA4hlen Sie Neues Schema und geben Sie ihm einen Namen, um "
                "ein weiteres zu \xC3\xB6" "ffnen.",
                "Il pool ha il suo schema predefinito: scegli Nuovo schema e dagli un nome per aprirne un altro.",
                "El grupo tiene su esquema predeterminado: elija Nuevo esquema y dele un nombre para abrir otro."}},
            {"schema_gone", {"The service no longer lists this schema.", "Le service ne liste plus ce sch\xC3\xA9ma.",
                "Der Dienst listet dieses Schema nicht mehr.", "Il servizio non elenca pi\xC3\xB9 questo schema.",
                "El servicio ya no muestra este esquema."}},
            {"new_version", {"New version of the schema", "Nouvelle version du sch\xC3\xA9ma",
                "Neue Version des Schemas", "Nuova versione dello schema", "Nueva versi\xC3\xB3n del esquema"}},
            {"destroy_schema", {"Destroy the schema", "D\xC3\xA9truire le sch\xC3\xA9ma", "Schema zerst\xC3\xB6ren",
                "Distruggi lo schema", "Destruir el esquema"}},
            {"say_schema", {"Schema {s}, version {n}.", "Sch\xC3\xA9ma {s}, version {n}.", "Schema {s}, Version {n}.",
                "Schema {s}, versione {n}.", "Esquema {s}, versi\xC3\xB3n {n}."}},
            {"relay_url", {"Address of the relay", "Adresse du relais", "Adresse des Relais", "Indirizzo del relay",
                           "Direcci\xC3\xB3n del relevo"}},
            {"grant", {"Grant of the operator", "Autorisation de l'op\xC3\xA9rateur", "Berechtigung des Betreibers",
                       "Autorizzazione dell'operatore", "Autorizaci\xC3\xB3n del operador"}},
            {"create", {"Create the session", "Cr\xC3\xA9" "er la session", "Sitzung erstellen", "Crea la sessione",
                        "Crear la sesi\xC3\xB3n"}},
            {"accept", {"Assign every computer waiting", "Affecter tous les postes en attente",
                "Alle wartenden Rechner zuweisen", "Assegna tutti i computer in attesa",
                "Asignar todos los equipos en espera"}},
            {"assign", {"Assign", "Affecter", "Zuweisen", "Assegna", "Asignar"}},
            {"exclude", {"Exclude", "Exclure", "Ausschlie\xC3\x9F" "en", "Escludi", "Excluir"}},
            {"readmit", {"Readmit", "R\xC3\xA9" "admettre", "Wieder zulassen", "Riammetti", "Readmitir"}},
            {"pause", {"Pause", "Mettre en pause", "Pausieren", "Metti in pausa", "Pausar"}},
            {"resume", {"Resume", "Reprendre", "Fortsetzen", "Riprendi", "Reanudar"}},
            {"save_computer", {"Save this computer", "Enregistrer ce poste", "Diesen Rechner speichern",
                "Salva questo computer", "Guardar este equipo"}},
            {"group_pool", {"The students of the infrastructure", "Les \xC3\xA9l\xC3\xA8ves de l'infrastructure",
                "Die Sch\xC3\xBCler der Infrastruktur", "Gli studenti dell'infrastruttura",
                "Los alumnos de la infraestructura"}},
            {"pool_student", {"Student", "\xC3\x89l\xC3\xA8ve", "Sch\xC3\xBCler", "Studente", "Alumno"}},
            {"pool_student_hint", {"Each computer that asks to join, those of the session and those set aside.",
                "Chaque poste qui demande \xC3\xA0 rejoindre, ceux de la session et ceux \xC3\xA9" "cart\xC3\xA9s.",
                "Jeder Rechner, der beitreten m\xC3\xB6" "chte, die der Sitzung und die ausgeschlossenen.",
                "Ogni computer che chiede di unirsi, quelli della sessione e quelli esclusi.",
                "Cada equipo que pide unirse, los de la sesi\xC3\xB3n y los apartados."}},
            {"state_waiting", {"new, waiting for its master", "nouveau, en attente du ma\xC3\xAEtre",
                "neu, wartet auf den Meister", "nuovo, in attesa del maestro", "nuevo, espera a su maestro"}},
            {"state_returning", {"waiting, assigned before",
                "en attente, d\xC3\xA9j\xC3\xA0 affect\xC3\xA9 auparavant", "wartet, fr\xC3\xBCher schon zugewiesen",
                "in attesa, gi\xC3\xA0 assegnato in passato", "en espera, ya asignado antes"}},
            {"state_joining", {"joining at the next iteration", "entre \xC3\xA0 la prochaine it\xC3\xA9ration",
                "tritt mit der n\xC3\xA4" "chsten Iteration bei", "entra alla prossima iterazione",
                "entra en la pr\xC3\xB3xima iteraci\xC3\xB3n"}},
            {"state_assigned", {"assigned", "affect\xC3\xA9", "zugewiesen", "assegnato", "asignado"}},
            {"state_leaving", {"leaving with its update", "sort avec sa mise \xC3\xA0 jour",
                "geht mit seiner Aktualisierung", "esce con il suo aggiornamento",
                "sale con su actualizaci\xC3\xB3n"}},
            {"state_excluded", {"excluded", "exclu", "ausgeschlossen", "escluso", "excluido"}},
            {"pick_student", {"Choose in the list a student this action applies to.",
                "Choisissez dans la liste un \xC3\xA9l\xC3\xA8ve auquel cette action s'applique.",
                "W\xC3\xA4hlen Sie in der Liste einen Sch\xC3\xBCler, f\xC3\xBCr den diese Aktion gilt.",
                "Scegli nella lista uno studente a cui si applica questa azione.",
                "Elija en la lista un alumno al que se aplique esta acci\xC3\xB3n."}},
            {"group_computer", {"This computer in the infrastructure", "Ce poste dans l'infrastructure",
                "Dieser Rechner in der Infrastruktur", "Questo computer nell'infrastruttura",
                "Este equipo en la infraestructura"}},
            {"computer_name", {"Name for the master", "Nom pour le ma\xC3\xAEtre", "Name f\xC3\xBCr den Meister",
                "Nome per il maestro", "Nombre para el maestro"}},
            {"computer_name_hint", {"The name the window of the master gives this computer.",
                "Le nom sous lequel la fen\xC3\xAAtre du ma\xC3\xAEtre pr\xC3\xA9sente ce poste.",
                "Der Name, unter dem das Fenster des Meisters diesen Rechner zeigt.",
                "Il nome con cui la finestra del maestro presenta questo computer.",
                "El nombre con el que la ventana del maestro presenta este equipo."}},
            {"available", {"Takes part on its own", "Participe de lui-m\xC3\xAAme", "Nimmt selbst\xC3\xA4ndig teil",
                "Partecipa da s\xC3\xA9", "Participa por s\xC3\xAD mismo"}},
            {"available_hint", {"Asks to join each session of its master, which assigns it.",
                "Demande \xC3\xA0 rejoindre chaque session de son ma\xC3\xAEtre, qui l'affecte.",
                "Bittet um Aufnahme in jede Sitzung seines Meisters, der ihn zuweist.",
                "Chiede di unirsi a ogni sessione del suo maestro, che lo assegna.",
                "Pide unirse a cada sesi\xC3\xB3n de su maestro, que lo asigna."}},
            {"show_key", {"Copy the fingerprint", "Copier l'empreinte", "Fingerabdruck kopieren",
                          "Copia l'impronta", "Copiar la huella"}},
            {"dissolve", {"Dissolve", "Dissoudre", "Aufl\xC3\xB6sen", "Sciogli", "Disolver"}},
            {"export", {"Export the model", "Exporter le mod\xC3\xA8le", "Modell exportieren", "Esporta il modello",
                        "Exportar el modelo"}},
            {"purge", {"Purge", "Purger", "Bereinigen", "Elimina", "Purgar"}},
            {"join", {"Join", "Rejoindre", "Beitreten", "Unisciti", "Unirse"}},
            {"leave", {"Leave", "Quitter", "Verlassen", "Lascia", "Abandonar"}},
            {"inventory", {"Take an inventory", "Faire l'inventaire", "Inventur starten", "Fai l'inventario",
                           "Hacer el inventario"}},
            {"save", {"Save", "Enregistrer", "Speichern", "Salva", "Guardar"}},
            {"key_copied", {"The fingerprint of the master is in the clipboard: it is what each student pins.",
                            "L'empreinte du ma\xC3\xAEtre est dans le presse-papiers : chaque \xC3\xA9l\xC3\xA8ve "
                            "l'\xC3\xA9pingle.",
                            "Der Fingerabdruck des Meisters ist in der Zwischenablage: jeder Sch\xC3\xBCler heftet "
                            "ihn an.",
                            "L'impronta del maestro \xC3\xA8 negli appunti: ogni studente la fissa.",
                            "La huella del maestro est\xC3\xA1 en el portapapeles: cada alumno la fija."}},
            {"done", {"Done.", "Fait.", "Erledigt.", "Fatto.", "Hecho."}},
            {"confirm", {"Albireo-Training will do the following as an administrator:",
                         "Albireo-Training va effectuer en administrateur :",
                         "Albireo-Training f\xC3\xBChrt als Administrator Folgendes aus:",
                         "Albireo-Training eseguir\xC3\xA0 come amministratore:",
                         "Albireo-Training har\xC3\xA1 lo siguiente como administrador:"}},
            {"force", {"The relay has not been told yet. Do it on this computer alone? The relay is told nothing.",
                       "Le relais n'a pas encore \xC3\xA9t\xC3\xA9 inform\xC3\xA9. Le faire sur ce poste "
                       "seulement ? Le relais n'en saura rien.",
                       "Das Relais wurde noch nicht informiert. Nur auf diesem Computer ausf\xC3\xBChren?",
                       "Il relay non \xC3\xA8 ancora stato informato. Farlo solo su questo computer?",
                       "El relevo a\xC3\xBAn no ha sido informado. \xC2\xBFHacerlo solo en este equipo?"}},
            {"daily_quota_form", {"The daily quota is 0, for no bound, or a whole number of MB from 64 to 16777216.",
                "Le quota quotidien vaut 0, sans limite, ou un nombre entier de Mo de 64 \xC3\xA0 16777216.",
                "Das Tageskontingent ist 0, ohne Grenze, oder eine ganze Zahl von MB zwischen 64 und 16777216.",
                "La quota giornaliera vale 0, senza limite, o un numero intero di MB da 64 a 16777216.",
                "La cuota diaria es 0, sin l\xC3\xADmite, o un n\xC3\xBAmero entero de MB de 64 a 16777216."}},
            {"yes_no", {"Answer yes or no for the fictive values.", "R\xC3\xA9pondez oui ou non pour les valeurs "
                        "fictives.", "Antworten Sie ja oder nein f\xC3\xBCr die fiktiven Werte.",
                        "Rispondete s\xC3\xAC o no per i valori fittizi.",
                        "Responda s\xC3\xAD o no para los valores ficticios."}},
            {"key_not_copied", {"The fingerprint could not be copied; here it is:",
                                "L'empreinte n'a pas pu \xC3\xAAtre copi\xC3\xA9" "e ; la voici :",
                                "Der Fingerabdruck konnte nicht kopiert werden:",
                                "Impossibile copiare l'impronta:", "No se pudo copiar la huella:"}},
            {"policy_changed", {"The policy changed since the window read it: check the fields, then save again.",
                                "La politique a chang\xC3\xA9 depuis sa lecture par la fen\xC3\xAAtre : "
                                "v\xC3\xA9rifiez les champs, puis enregistrez de nouveau.",
                                "Die Richtlinie hat sich seit dem Lesen ge\xC3\xA4ndert: Felder pr\xC3\xBC" "fen und "
                                "erneut speichern.",
                                "La politica \xC3\xA8 cambiata dalla lettura: controllate i campi e salvate di nuovo.",
                                "La pol\xC3\xADtica cambi\xC3\xB3 desde su lectura: revise los campos y guarde de "
                                "nuevo."}},
            {"architecture", {"Architecture (cygnus-test, -s, -m)",
                              "Architecture (cygnus-test, -s, -m)",
                              "Architektur (cygnus-test, -s, -m)",
                              "Architettura (cygnus-test, -s, -m)",
                              "Arquitectura (cygnus-test, -s, -m)"}},
            {"objective", {"Objective", "Objectif", "Ziel", "Obiettivo", "Objetivo"}},
            {"data_folder", {"Folder of the data of the master",
                             "Dossier des donn\xC3\xA9" "es du ma\xC3\xAEtre",
                             "Datenordner des Masters",
                             "Cartella dei dati del master",
                             "Carpeta de los datos del maestro"}},
            {"teachers", {"Teachers (model:weight; ...)",
                          "Enseignants (mod\xC3\xA8le:poids ; ...)",
                          "Lehrer (Modell:Gewicht; ...)",
                          "Insegnanti (modello:peso; ...)",
                          "Profesores (modelo:peso; ...)"}},
            {"dialogues", {"Dialogues to generate",
                           "Dialogues \xC3\xA0 g\xC3\xA9n\xC3\xA9rer",
                           "Zu erzeugende Dialoge",
                           "Dialoghi da generare",
                           "Di\xC3\xA1logos que generar"}},
            {"languages", {"Languages (fr;en;de;es;it)",
                           "Langues (fr;en;de;es;it)",
                           "Sprachen (fr;en;de;es;it)",
                           "Lingue (fr;en;de;es;it)",
                           "Idiomas (fr;en;de;es;it)"}},
            {"generate", {"Generate the dialogues",
                          "G\xC3\xA9n\xC3\xA9rer les dialogues",
                          "Dialoge erzeugen",
                          "Genera i dialoghi",
                          "Generar los di\xC3\xA1logos"}},
            {"stop_generation", {"Stop the generation",
                                 "Arr\xC3\xAAter la g\xC3\xA9n\xC3\xA9ration",
                                 "Erzeugung anhalten",
                                 "Ferma la generazione",
                                 "Detener la generaci\xC3\xB3n"}},
            {"clear_generation", {"Erase the dialogues",
                                  "Effacer les dialogues",
                                  "Dialoge l\xC3\xB6schen",
                                  "Cancella i dialoghi",
                                  "Borrar los di\xC3\xA1logos"}},
            {"no_teacher", {"Name one teacher at least, by its identifier among the models of Albireo.",
                            "Nommez au moins un enseignant, par son identifiant parmi les mod\xC3\xA8les d'Albireo.",
                            "Geben Sie mindestens einen Lehrer mit seiner Kennung unter den Modellen von Albireo an.",
                            "Indicate almeno un insegnante con il suo identificativo tra i modelli di Albireo.",
                            "Indique al menos un profesor por su identificador entre los modelos de Albireo."}},
            {"bad_choice", {"Check the fields: the objective is foundation, distillation or fine_tuning, and the "
                            "weights of the teachers are numbers.",
                            "V\xC3\xA9rifiez les champs : l'objectif vaut foundation, distillation ou fine_tuning, "
                            "et les poids des enseignants sont des nombres.",
                            "Pr\xC3\xBC" "fen Sie die Felder: Ziel foundation, distillation oder fine_tuning, "
                            "Gewichte der Lehrer als Zahlen.",
                            "Controllate i campi: obiettivo foundation, distillation o fine_tuning, pesi degli "
                            "insegnanti numerici.",
                            "Revise los campos: objetivo foundation, distillation o fine_tuning, y los pesos de los "
                            "profesores son n\xC3\xBAmeros."}},
            {"generation", {"Dialogues of the distillation",
                            "Dialogues de la distillation",
                            "Dialoge der Destillation",
                            "Dialoghi della distillazione",
                            "Di\xC3\xA1logos de la destilaci\xC3\xB3n"}},
            {"held", {"held", "gard\xC3\xA9s", "gespeichert", "conservati", "guardados"}},
            {"generated_count", {"generated", "g\xC3\xA9n\xC3\xA9r\xC3\xA9s", "erzeugt", "generati", "generados"}},
            {"teacher_rank", {"teacher", "enseignant", "Lehrer", "insegnante", "profesor"}},
            {"of", {"of", "sur", "von", "su", "de"}},
            {"kept", {"kept", "gard\xC3\xA9s", "behalten", "conservati", "guardados"}},
            {"questions", {"questions", "questions", "Fragen", "domande", "preguntas"}},
            {"refused", {"refused", "refus\xC3\xA9s", "abgelehnt", "rifiutati", "rechazados"}},
            {"error_label", {"error", "erreur", "Fehler", "errore", "error"}},
            {"step_preparing", {"preparing",
                                "pr\xC3\xA9paration",
                                "Vorbereitung",
                                "preparazione",
                                "preparaci\xC3\xB3n"}},
            {"step_reading", {"reading the documents",
                              "lecture des documents",
                              "Lesen der Dokumente",
                              "lettura dei documenti",
                              "lectura de los documentos"}},
            {"step_downloading", {"downloading",
                                  "t\xC3\xA9l\xC3\xA9" "chargement",
                                  "Herunterladen",
                                  "download",
                                  "descarga"}},
            {"step_loading", {"loading", "chargement", "Laden", "caricamento", "carga"}},
            {"step_generating", {"generating",
                                 "g\xC3\xA9n\xC3\xA9ration",
                                 "Erzeugung",
                                 "generazione",
                                 "generaci\xC3\xB3n"}},
            {"step_done", {"done", "termin\xC3\xA9" "e", "beendet", "terminata", "terminada"}},
            {"step_stopped", {"stopped", "arr\xC3\xAAt\xC3\xA9" "e", "angehalten", "fermata", "detenida"}},
            {"step_failed", {"failed", "en \xC3\xA9" "chec", "fehlgeschlagen", "non riuscita", "fallida"}},
            {"installed", {"installed", "install\xC3\xA9", "installiert", "installato", "instalado"}},
            {"to_download", {"to download",
                             "\xC3\xA0 t\xC3\xA9l\xC3\xA9" "charger",
                             "herunterzuladen",
                             "da scaricare",
                             "por descargar"}},
            {"served", {"served", "servi", "bereitgestellt", "servito", "servido"}},
            {"frozen", {"The subscription keeps the policy it joined with until it ends.",
                        "L'abonnement garde la politique de son adh\xC3\xA9sion jusqu'\xC3\xA0 sa fin.",
                        "Das Abonnement beh\xC3\xA4lt die Richtlinie seines Beitritts bis zu seinem Ende.",
                        "L'abbonamento mantiene la politica della sua adesione fino alla fine.",
                        "La suscripci\xC3\xB3n conserva la pol\xC3\xADtica de su adhesi\xC3\xB3n hasta su fin."}},
            {"group_documents", {"Documents read", "Documents lus", "Gelesene Dokumente", "Documenti letti",
                                 "Documentos le\xC3\xAD" "dos"}},
            {"group_fictive", {"Fictive values", "Valeurs fictives", "Fiktive Werte", "Valori fittizi",
                               "Valores ficticios"}},
            {"group_session", {"The session", "La session", "Die Sitzung", "La sessione", "La sesi\xC3\xB3n"}},
            {"group_rounds", {"The rounds", "Les tours", "Die Runden", "I turni", "Los turnos"}},
            {"group_distillation", {"The distillation", "La distillation", "Die Destillation", "La distillazione",
                                    "La destilaci\xC3\xB3n"}},
            {"group_identity", {"The master of this infrastructure", "Le ma\xC3\xAEtre de cette infrastructure",
                "Der Meister dieser Infrastruktur", "Il maestro di questa infrastruttura",
                "El maestro de esta infraestructura"}},
            {"master_fingerprint", {"Fingerprint of its identity", "Empreinte de son identit\xC3\xA9",
                "Fingerabdruck seiner Identit\xC3\xA4t", "Impronta della sua identit\xC3\xA0",
                "Huella de su identidad"}},
            {"lead", {"Lead this infrastructure", "Diriger cette infrastructure",
                "Diese Infrastruktur leiten", "Dirigere questa infrastruttura",
                "Dirigir esta infraestructura"}},
            {"follow", {"Follow this master", "Suivre ce ma\xC3\xAEtre", "Diesem Meister folgen",
                "Seguire questo maestro", "Seguir a este maestro"}},
            {"lead_warning", {"This computer becomes the master of the infrastructure. The identity it draws "
                "stays on it, and its fingerprint is what the other computers pin. It is drawn once.",
                "Cet ordinateur devient le ma\xC3\xAEtre de l'infrastructure. L'identit\xC3\xA9 qu'il tire y "
                "reste, et son empreinte est ce que les autres ordinateurs \xC3\xA9pinglent. Elle est tir\xC3\xA9" "e "
                "une seule fois.",
                "Dieser Computer wird der Meister der Infrastruktur. Die gezogene Identit\xC3\xA4t bleibt auf "
                "ihm, und ihr Fingerabdruck ist das, was die anderen Computer anheften. Sie wird einmal gezogen.",
                "Questo computer diventa il maestro dell'infrastruttura. L'identit\xC3\xA0 che estrae resta su "
                "di esso, e la sua impronta \xC3\xA8 ci\xC3\xB2 che gli altri computer fissano. \xC3\x88 estratta "
                "una sola volta.",
                "Este ordenador se convierte en el maestro de la infraestructura. La identidad que extrae "
                "permanece en \xC3\xA9l, y su huella es lo que los dem\xC3\xA1s ordenadores fijan. Se extrae una "
                "sola vez."}},
            {"fingerprint_form", {"A fingerprint holds 64 hexadecimal digits.",
                "Une empreinte compte 64 chiffres hexad\xC3\xA9" "cimaux.",
                "Ein Fingerabdruck umfasst 64 hexadezimale Zeichen.",
                "Un'impronta conta 64 cifre esadecimali.",
                "Una huella tiene 64 cifras hexadecimales."}},
            {"group_relay", {"The relay", "Le relais", "Das Relais", "Il rel\xC3\xA8", "El rel\xC3\xA9"}},
            {"group_exchanges", {"Exchanges with the relay", "\xC3\x89" "changes avec le relais",
                "Austausch mit dem Relais", "Scambi con il rel\xC3\xA8", "Intercambios con el rel\xC3\xA9"}},
            {"choose", {"Choose", "Choisir", "W\xC3\xA4hlen", "Scegli", "Elegir"}},
            {"unit_mb", {"MB", "Mo", "MB", "MB", "MB"}},
            {"unit_rounds", {"rounds", "tours", "Runden", "turni", "turnos"}},
            {"unit_minutes", {"minutes", "minutes", "Minuten", "minuti", "minutos"}},
            {"unit_students", {"students", "\xC3\xA9l\xC3\xA8ves", "Sch\xC3\xBCler", "allievi", "alumnos"}},
            {"unit_dialogues", {"dialogues", "dialogues", "Dialoge", "dialoghi", "di\xC3\xA1logos"}},
            {"unit_percent", {"%", "%", "%", "%", "%"}},
            {"included_folders_hint", {"Empty: the document folders of the account.",
                                       "Vide : les dossiers de documents du compte.",
                                       "Leer: die Dokumentordner des Kontos.",
                                       "Vuoto: le cartelle dei documenti dell'account.",
                                       "Vac\xC3\xADo: las carpetas de documentos de la cuenta."}},
            {"excluded_folders_hint", {"Never walked, even under a folder that is read.",
                                       "Jamais parcourus, m\xC3\xAAme sous un dossier lu.",
                                       "Nie durchlaufen, auch unter einem gelesenen Ordner.",
                                       "Mai percorse, nemmeno sotto una cartella letta.",
                                       "Nunca recorridas, ni siquiera bajo una carpeta le\xC3\xAD" "da."}},
            {"max_file_mb_hint", {"Beyond this size a document is left out.",
                                  "Au-del\xC3\xA0 de cette taille, un document est \xC3\xA9" "cart\xC3\xA9.",
                                  "\xC3\x9C" "ber dieser Gr\xC3\xB6\xC3\x9F" "e bleibt ein Dokument "
                                  "drau\xC3\x9F" "en.",
                                  "Oltre questa dimensione un documento \xC3\xA8 lasciato da parte.",
                                  "Por encima de este tama\xC3\xB1o, un documento queda fuera."}},
            {"pseudonymize_hint", {"Pseudalis writes fictive values before anything leaves this computer.",
                                   "Pseudalis \xC3\xA9" "crit des valeurs fictives avant que rien ne quitte cet "
                                   "ordinateur.",
                                   "Pseudalis schreibt fiktive Werte, bevor etwas diesen Rechner verl\xC3\xA4sst.",
                                   "Pseudalis scrive valori fittizi prima che qualcosa lasci questo computer.",
                                   "Pseudalis escribe valores ficticios antes de que nada salga de este ordenador."}},
            {"import_folder_hint", {"Follows a rule of its own, apart from the walk of the computer.",
                                    "Suit sa propre r\xC3\xA8gle, \xC3\xA0 part du parcours de l'ordinateur.",
                                    "Folgt einer eigenen Regel, abseits des Durchlaufs des Rechners.",
                                    "Segue una regola propria, a parte il percorso del computer.",
                                    "Sigue una regla propia, aparte del recorrido del ordenador."}},
            {"import_pseudonymize_hint", {"The documents of that folder are written with fictive values too.",
                                          "Les documents de ce dossier sont eux aussi \xC3\xA9" "crits en valeurs "
                                          "fictives.",
                                          "Die Dokumente dieses Ordners werden ebenfalls mit fiktiven Werten "
                                          "geschrieben.",
                                          "Anche i documenti di quella cartella sono scritti con valori fittizi.",
                                          "Los documentos de esa carpeta tambi\xC3\xA9n se escriben con valores "
                                          "ficticios."}},
            {"title_hint", {"The name the students read in the directory.",
                            "Le nom que les \xC3\xA9l\xC3\xA8ves lisent dans l'annuaire.",
                            "Der Name, den die Sch\xC3\xBCler im Verzeichnis lesen.",
                            "Il nome che gli allievi leggono nell'elenco.",
                            "El nombre que los alumnos leen en el directorio."}},
            {"architecture_hint", {"The form of the model the session trains.",
                                   "La forme du mod\xC3\xA8le que la session entra\xC3\xAEne.",
                                   "Die Form des Modells, das die Sitzung trainiert.",
                                   "La forma del modello che la sessione addestra.",
                                   "La forma del modelo que la sesi\xC3\xB3n entrena."}},
            {"objective_hint", {
                "A foundation learns from texts, a distillation from a teacher, a fine tuning takes up an export, "
                "and adapters fine-tune a model of Albireo.",
                "Une fondation apprend de textes, une distillation d'un enseignant, un r\xC3\xA9glage fin reprend un "
                "export, et des adaptateurs affinent un mod\xC3\xA8le d'Albireo.",
                "Eine Grundlage lernt aus Texten, eine Destillation von einem Lehrer, eine Feinabstimmung setzt einen "
                "Export fort, und Adapter verfeinern ein Modell von Albireo.",
                "Una fondazione impara dai testi, una distillazione da un insegnante, una messa a punto riprende un "
                "export, e gli adattatori affinano un modello di Albireo.",
                "Una fundaci\xC3\xB3n aprende de textos, una destilaci\xC3\xB3n de un maestro, un ajuste fino "
                "retoma una exportaci\xC3\xB3n, y los adaptadores afinan un modelo de Albireo."}},
            {"rounds_hint", {"The session closes once they are done.", "La session se ferme une fois faits.",
                             "Die Sitzung schlie\xC3\x9Ft, sobald sie getan sind.",
                             "La sessione si chiude una volta fatti.", "La sesi\xC3\xB3n se cierra una vez hechos."}},
            {"round_minutes_hint", {"What a round leaves to the students that joined it.",
                                    "Ce qu'un tour laisse aux \xC3\xA9l\xC3\xA8ves qui l'ont rejoint.",
                                    "Was eine Runde den Sch\xC3\xBClern l\xC3\xA4sst, die ihr beigetreten sind.",
                                    "Quello che un turno lascia agli allievi che vi hanno aderito.",
                                    "Lo que un turno deja a los alumnos que se unieron."}},
            {"min_students_hint", {"Under this number a round waits.", "En dessous de ce nombre, un tour attend.",
                                   "Unter dieser Zahl wartet eine Runde.", "Sotto questo numero un turno aspetta.",
                                   "Por debajo de este n\xC3\xBAmero, un turno espera."}},
            {"teachers_hint", {"The models of Albireo that answer, by their identifier.",
                               "Les mod\xC3\xA8les d'Albireo qui r\xC3\xA9pondent, par leur identifiant.",
                               "Die Modelle von Albireo, die antworten, mit ihrer Kennung.",
                               "I modelli di Albireo che rispondono, con il loro identificativo.",
                               "Los modelos de Albireo que responden, por su identificador."}},
            {"dialogues_hint", {"How many the teachers write for the session.",
                                "Combien les enseignants en \xC3\xA9" "crivent pour la session.",
                                "Wie viele die Lehrer f\xC3\xBCr die Sitzung schreiben.",
                                "Quanti ne scrivono gli insegnanti per la sessione.",
                                "Cu\xC3\xA1ntos escriben los maestros para la sesi\xC3\xB3n."}},
            {"languages_hint", {"The languages of the dialogues, separated by a semicolon.",
                                "Les langues des dialogues, s\xC3\xA9par\xC3\xA9" "es par un point-virgule.",
                                "Die Sprachen der Dialoge, durch Semikolon getrennt.",
                                "Le lingue dei dialoghi, separate da un punto e virgola.",
                                "Los idiomas de los di\xC3\xA1logos, separados por punto y coma."}},
            // A distillation whose students write their dialogues (D25): the policy of a computer, the page of the
            // master, the list of the pool and the page of the student.
            {"teacher_generation", {"Writes the dialogues of its master",
                "\xC3\x89" "crit les dialogues de son ma\xC3\xAEtre",
                "Schreibt die Dialoge seines Meisters",
                "Scrive i dialoghi del suo maestro",
                "Escribe los di\xC3\xA1logos de su maestro"}},
            {"teacher_generation_hint", {"With the generative models of its Albireo, for a distillation of its master.",
                "Avec les mod\xC3\xA8les g\xC3\xA9n\xC3\xA9ratifs de son Albireo, pour une distillation de son "
                "ma\xC3\xAEtre.",
                "Mit den generativen Modellen seines Albireo, f\xC3\xBCr eine Destillation seines Meisters.",
                "Con i modelli generativi del suo Albireo, per una distillazione del suo maestro.",
                "Con los modelos generativos de su Albireo, para una destilaci\xC3\xB3n de su maestro."}},
            // Whether the teachers of this computer write examples on passages of its documents (D30).
            {"teacher_documents", {"Its teachers write on its documents",
                "Ses enseignants \xC3\xA9" "crivent sur ses documents",
                "Seine Lehrer schreiben auf seinen Dokumenten",
                "I suoi insegnanti scrivono sui suoi documenti",
                "Sus profesores escriben sobre sus documentos"}},
            {"teacher_documents_hint", {"Passages of the documents this computer gives a session reach the generative "
                "models of its own Albireo, on this computer, for the examples of its master; from the next "
                "subscription.",
                "Des passages des documents que ce poste donne \xC3\xA0 une session vont aux mod\xC3\xA8les "
                "g\xC3\xA9n\xC3\xA9ratifs de son propre Albireo, sur ce poste, pour les exemples de son "
                "ma\xC3\xAEtre ; d\xC3\xA8s l'abonnement suivant.",
                "Passagen der Dokumente, die dieser Computer einer Sitzung gibt, gehen an die generativen Modelle "
                "seines eigenen Albireo, auf diesem Computer, f\xC3\xBCr die Beispiele seines Meisters; ab dem "
                "n\xC3\xA4" "chsten Abonnement.",
                "Passaggi dei documenti che questo computer d\xC3\xA0 a una sessione vanno ai modelli generativi del "
                "suo Albireo, su questo computer, per gli esempi del suo maestro; dal prossimo abbonamento.",
                "Pasajes de los documentos que este equipo da a una sesi\xC3\xB3n van a los modelos generativos de su "
                "propio Albireo, en este equipo, para los ejemplos de su maestro; desde la pr\xC3\xB3xima "
                "suscripci\xC3\xB3n."}},
            {"refused_licenses", {"Licenses refused (text; ...)",
                "Licences refus\xC3\xA9" "es (texte ; ...)",
                "Abgelehnte Lizenzen (Text; ...)",
                "Licenze rifiutate (testo; ...)",
                "Licencias rechazadas (texto; ...)"}},
            {"refused_licenses_hint", {"A model whose license holds one of these texts, or names none, writes nothing "
                "here.",
                "Un mod\xC3\xA8le dont la licence contient l'un de ces textes, ou qui n'en indique aucune, n'\xC3\xA9"
                "crit rien ici.",
                "Ein Modell, dessen Lizenz einen dieser Texte enth\xC3\xA4lt oder das keine angibt, schreibt hier "
                "nichts.",
                "Un modello la cui licenza contiene uno di questi testi, o che non ne indica alcuna, non scrive nulla "
                "qui.",
                "Un modelo cuya licencia contiene uno de estos textos, o que no indica ninguna, no escribe nada "
                "aqu\xC3\xAD."}},
            {"students_write", {"The students write the dialogues",
                "Les \xC3\xA9l\xC3\xA8ves \xC3\xA9" "crivent les dialogues",
                "Die Sch\xC3\xBCler schreiben die Dialoge",
                "Gli studenti scrivono i dialoghi",
                "Los alumnos escriben los di\xC3\xA1logos"}},
            {"students_write_hint", {"Each student writes its own with its Albireo and the teachers listed; this "
                "computer sends none.",
                "Chaque \xC3\xA9l\xC3\xA8ve \xC3\xA9" "crit les siens avec son Albireo et les enseignants "
                "list\xC3\xA9s ; ce poste n'en envoie aucun.",
                "Jeder Sch\xC3\xBCler schreibt seine eigenen mit seinem Albireo und den aufgef\xC3\xBChrten Lehrern; "
                "dieser Computer sendet keine.",
                "Ogni studente scrive i propri con il suo Albireo e gli insegnanti elencati; questo computer non ne "
                "invia.",
                "Cada alumno escribe los suyos con su Albireo y los profesores de la lista; este equipo no env\xC3\xAD"
                "a ninguno."}},
            // The examples the students write on their documents as well (D30), and the tasks on passages.
            {"students_documents", {"On their documents as well",
                "Sur leurs documents aussi",
                "Auch auf ihren Dokumenten",
                "Anche sui loro documenti",
                "Tambi\xC3\xA9n sobre sus documentos"}},
            {"students_documents_hint", {"Each student also writes examples on passages of its documents, as its "
                "policy gives them; its updates then go noised, on its budget.",
                "Chaque \xC3\xA9l\xC3\xA8ve \xC3\xA9" "crit aussi des exemples sur des passages de ses documents, "
                "comme sa politique les donne ; ses mises \xC3\xA0 jour partent alors bruit\xC3\xA9" "es, sur son "
                "budget.",
                "Jeder Sch\xC3\xBCler schreibt auch Beispiele zu Passagen seiner Dokumente, wie seine Richtlinie sie "
                "gibt; seine Aktualisierungen gehen dann verrauscht, auf sein Budget.",
                "Ogni studente scrive anche esempi su passaggi dei suoi documenti, come la sua politica li concede; i "
                "suoi aggiornamenti partono allora con rumore, sul suo budget.",
                "Cada alumno escribe tambi\xC3\xA9n ejemplos sobre pasajes de sus documentos, como su pol\xC3\xAD"
                "tica los da; sus actualizaciones salen entonces con ruido, sobre su presupuesto."}},
            {"tasks", {"Tasks on passages (task; ...)",
                "T\xC3\xA2" "ches sur les passages (t\xC3\xA2" "che ; ...)",
                "Aufgaben zu Passagen (Aufgabe; ...)",
                "Compiti sui passaggi (compito; ...)",
                "Tareas sobre los pasajes (tarea; ...)"}},
            {"tasks_hint", {"summary; explanation; questions; translation; tool_calls.",
                "summary ; explanation ; questions ; translation ; tool_calls.",
                "summary; explanation; questions; translation; tool_calls.",
                "summary; explanation; questions; translation; tool_calls.",
                "summary; explanation; questions; translation; tool_calls."}},
            {"bad_tasks", {"Tasks on passages: summary, explanation, questions, translation or tool_calls, separated "
                "by semicolons, each once; a translation alone needs two languages.",
                "T\xC3\xA2" "ches sur les passages : summary, explanation, questions, translation ou tool_calls, "
                "s\xC3\xA9par\xC3\xA9" "es par des points-virgules, chacune une fois ; une traduction seule "
                "demande deux langues.",
                "Aufgaben zu Passagen: summary, explanation, questions, translation oder tool_calls, durch Semikolons "
                "getrennt, jede einmal; eine \xC3\x9C" "bersetzung allein braucht zwei Sprachen.",
                "Compiti sui passaggi: summary, explanation, questions, translation o tool_calls, separati da punti e "
                "virgola, ciascuno una volta; una traduzione da sola richiede due lingue.",
                "Tareas sobre los pasajes: summary, explanation, questions, translation o tool_calls, separadas por "
                "punto y coma, cada una una vez; una traducci\xC3\xB3n sola necesita dos idiomas."}},
            {"documents_need_students", {"The students write on their documents when they write the dialogues.",
                "Les \xC3\xA9l\xC3\xA8ves \xC3\xA9" "crivent sur leurs documents quand ils \xC3\xA9" "crivent les "
                "dialogues.",
                "Die Sch\xC3\xBCler schreiben auf ihren Dokumenten, wenn sie die Dialoge schreiben.",
                "Gli studenti scrivono sui loro documenti quando scrivono i dialoghi.",
                "Los alumnos escriben sobre sus documentos cuando escriben los di\xC3\xA1logos."}},
            {"task_summary", {"summary", "r\xC3\xA9sum\xC3\xA9", "Zusammenfassung", "riassunto", "resumen"}},
            {"task_explanation", {"explanation", "explication", "Erkl\xC3\xA4rung", "spiegazione",
                "explicaci\xC3\xB3n"}},
            {"task_questions", {"questions", "questions", "Fragen", "domande", "preguntas"}},
            {"task_translation", {"translation", "traduction", "\xC3\x9C" "bersetzung", "traduzione",
                "traducci\xC3\xB3n"}},
            {"task_tool_calls", {"tool calls", "appels d'outils", "Werkzeugaufrufe", "chiamate di strumenti",
                "llamadas a herramientas"}},
            {"say_master_documents", {"They write examples on their documents as well: {t}.",
                "Ils \xC3\xA9" "crivent aussi des exemples sur leurs documents : {t}.",
                "Sie schreiben auch Beispiele auf ihren Dokumenten: {t}.",
                "Scrivono anche esempi sui loro documenti: {t}.",
                "Escriben tambi\xC3\xA9n ejemplos sobre sus documentos: {t}."}},
            {"say_student_documents", {"It writes examples on its documents as well, as its policy gives them: {t}.",
                "Il \xC3\xA9" "crit aussi des exemples sur ses documents, comme sa politique les donne : {t}.",
                "Er schreibt auch Beispiele auf seinen Dokumenten, wie seine Richtlinie sie gibt: {t}.",
                "Scrive anche esempi sui suoi documenti, come la sua politica li concede: {t}.",
                "Escribe tambi\xC3\xA9n ejemplos sobre sus documentos, como su pol\xC3\xADtica los da: {t}."}},
            {"teacher_rule", {"Teacher of each student",
                "Enseignant de chaque \xC3\xA9l\xC3\xA8ve",
                "Lehrer jedes Sch\xC3\xBClers",
                "Insegnante di ogni studente",
                "Profesor de cada alumno"}},
            {"teacher_rule_hint", {"draw, by the weights of the teachers; assigned, chosen here for each student.",
                "draw, selon les poids des enseignants ; assigned, choisi ici pour chaque \xC3\xA9l\xC3\xA8ve.",
                "draw, nach den Gewichten der Lehrer; assigned, hier f\xC3\xBCr jeden Sch\xC3\xBCler gew\xC3\xA4hlt.",
                "draw, secondo i pesi degli insegnanti; assigned, scelto qui per ogni studente.",
                "draw, seg\xC3\xBAn los pesos de los profesores; assigned, elegido aqu\xC3\xAD para cada alumno."}},
            {"teacher_assigned", {"Teacher to assign",
                "Enseignant \xC3\xA0 affecter",
                "Zuzuweisender Lehrer",
                "Insegnante da assegnare",
                "Profesor que asignar"}},
            {"teacher_assigned_hint", {"For the student chosen in the list, among the teachers of the schema shown.",
                "Pour l'\xC3\xA9l\xC3\xA8ve choisi dans la liste, parmi les enseignants du sch\xC3\xA9ma "
                "affich\xC3\xA9.",
                "F\xC3\xBCr den in der Liste gew\xC3\xA4hlten Sch\xC3\xBCler, unter den Lehrern des angezeigten "
                "Schemas.",
                "Per lo studente scelto nell'elenco, tra gli insegnanti dello schema mostrato.",
                "Para el alumno elegido en la lista, entre los profesores del esquema mostrado."}},
            {"assign_teacher", {"Assign the teacher", "Affecter l'enseignant", "Lehrer zuweisen",
                "Assegna l'insegnante", "Asignar el profesor"}},
            {"teacher_draw", {"draw", "tirage", "Ziehung", "sorteggio", "sorteo"}},
            {"pick_teacher", {"Choose the teacher to assign.",
                "Choisissez l'enseignant \xC3\xA0 affecter.",
                "W\xC3\xA4hlen Sie den zuzuweisenden Lehrer.",
                "Scegli l'insegnante da assegnare.",
                "Elija el profesor que asignar."}},
            {"say_pool_teacher", {"teacher {t}", "enseignant {t}", "Lehrer {t}", "insegnante {t}", "profesor {t}"}},
            {"say_pool_contribution", {"contribution {s} % over {n} iterations",
                "contribution {s} % sur {n} it\xC3\xA9rations", "Beitrag {s} % \xC3\xBC" "ber {n} Iterationen",
                "contributo {s} % su {n} iterazioni", "contribuci\xC3\xB3n {s} % en {n} iteraciones"}},
            {"pool_teacher_generating", {"writing ({d})", "\xC3\xA9" "crit ({d})", "schreibt ({d})", "scrive ({d})",
                "escribe ({d})"}},
            {"pool_teacher_ready", {"ready ({d})", "pr\xC3\xAAt ({d})", "bereit ({d})", "pronto ({d})", "listo ({d})"}},
            {"pool_teacher_unavailable", {"unavailable ({r})", "indisponible ({r})", "nicht verf\xC3\xBCgbar ({r})",
                "non disponibile ({r})", "no disponible ({r})"}},
            {"reason_albireo", {"Albireo does not answer", "Albireo ne r\xC3\xA9pond pas", "Albireo antwortet nicht",
                "Albireo non risponde", "Albireo no responde"}},
            {"reason_license", {"license refused here", "licence refus\xC3\xA9" "e ici", "Lizenz hier abgelehnt",
                "licenza rifiutata qui", "licencia rechazada aqu\xC3\xAD"}},
            {"reason_space", {"not enough room", "place insuffisante", "zu wenig Platz", "spazio insufficiente",
                "espacio insuficiente"}},
            {"reason_teacher", {"model unknown to Albireo", "mod\xC3\xA8le inconnu d'Albireo",
                "Albireo unbekanntes Modell", "modello sconosciuto ad Albireo", "modelo desconocido para Albireo"}},
            {"reason_policy", {"refused by the policy", "refus\xC3\xA9 par la politique",
                "von der Richtlinie abgelehnt", "rifiutato dalla politica", "rechazado por la pol\xC3\xADtica"}},
            {"reason_busy", {"Albireo busy", "Albireo occup\xC3\xA9", "Albireo besch\xC3\xA4" "ftigt",
                "Albireo occupato", "Albireo ocupado"}},
            {"reason_failed", {"the writing failed", "l'\xC3\xA9" "criture a \xC3\xA9" "chou\xC3\xA9",
                "das Schreiben schlug fehl", "la scrittura non \xC3\xA8 riuscita", "la escritura fall\xC3\xB3"}},
            {"say_master_teachers", {"Each student writes {d} dialogues with each of its teachers ({r}).",
                "Chaque \xC3\xA9l\xC3\xA8ve \xC3\xA9" "crit {d} dialogues avec chacun de ses enseignants ({r}).",
                "Jeder Sch\xC3\xBCler schreibt {d} Dialoge mit jedem seiner Lehrer ({r}).",
                "Ogni studente scrive {d} dialoghi con ciascuno dei suoi insegnanti ({r}).",
                "Cada alumno escribe {d} di\xC3\xA1logos con cada uno de sus profesores ({r})."}},
            {"rule_draw", {"drawn by their weights", "tir\xC3\xA9s selon leurs poids", "nach ihren Gewichten gezogen",
                "estratti secondo i loro pesi", "sorteados seg\xC3\xBAn sus pesos"}},
            {"rule_assigned", {"assigned here", "affect\xC3\xA9s ici", "hier zugewiesen", "assegnati qui",
                "asignados aqu\xC3\xAD"}},
            {"say_student_task", {"Its master asks {n} dialogues with each teacher, in {l}.",
                "Son ma\xC3\xAEtre demande {n} dialogues avec chaque enseignant, en {l}.",
                "Sein Meister verlangt {n} Dialoge mit jedem Lehrer, in {l}.",
                "Il suo maestro chiede {n} dialoghi con ogni insegnante, in {l}.",
                "Su maestro pide {n} di\xC3\xA1logos con cada profesor, en {l}."}},
            {"say_student_teacher", {"Its teacher is {t}, of {p}, under the license {c}.",
                "Son enseignant est {t}, de {p}, sous la licence {c}.",
                "Sein Lehrer ist {t} von {p}, unter der Lizenz {c}.",
                "Il suo insegnante \xC3\xA8 {t}, di {p}, con la licenza {c}.",
                "Su profesor es {t}, de {p}, con la licencia {c}."}},
            {"say_teacher_generating", {"It writes its dialogues, {d} so far.",
                "Il \xC3\xA9" "crit ses dialogues, {d} pour l'instant.",
                "Er schreibt seine Dialoge, bisher {d}.",
                "Scrive i suoi dialoghi, {d} finora.",
                "Escribe sus di\xC3\xA1logos, {d} por ahora."}},
            {"say_teacher_ready", {"Its {d} dialogues are written.",
                "Ses {d} dialogues sont \xC3\xA9" "crits.",
                "Seine {d} Dialoge sind geschrieben.",
                "I suoi {d} dialoghi sono scritti.",
                "Sus {d} di\xC3\xA1logos est\xC3\xA1n escritos."}},
            {"say_teacher_unavailable", {"It writes nothing for now ({r}).",
                "Il n'\xC3\xA9" "crit rien pour l'instant ({r}).",
                "Er schreibt vorerst nichts ({r}).",
                "Per ora non scrive nulla ({r}).",
                "Por ahora no escribe nada ({r})."}},
            {"say_teacher_waiting", {"It waits for the teacher its master gives it.",
                "Il attend l'enseignant que lui donne son ma\xC3\xAEtre.",
                "Er wartet auf den Lehrer, den ihm sein Meister gibt.",
                "Attende l'insegnante che gli d\xC3\xA0 il suo maestro.",
                "Espera el profesor que le da su maestro."}},
            {"data_folder_hint", {"The documents the master shares out in parts; empty, the students learn on their "
                                  "own.", "Les documents que le ma\xC3\xAEtre r\xC3\xA9partit en parts ; vide, les "
                                  "\xC3\xA9l\xC3\xA8ves apprennent sur les leurs.",
                                  "Die Dokumente, die der Meister in Teile aufteilt; leer, lernen die Sch\xC3\xBCler "
                                  "mit ihren eigenen.",
                                  "I documenti che il maestro ripartisce in parti; vuoto, gli allievi imparano sui "
                                  "propri.",
                                  "Los documentos que el maestro reparte en partes; vac\xC3\xADo, los alumnos "
                                  "aprenden con los suyos."}},
            {"relay_url_hint", {"Where the sessions of this computer pass.",
                                "Par o\xC3\xB9 passent les sessions de cet ordinateur.",
                                "Wor\xC3\xBC" "ber die Sitzungen dieses Rechners laufen.",
                                "Dove passano le sessioni di questo computer.",
                                "Por d\xC3\xB3nde pasan las sesiones de este ordenador."}},
            {"grant_hint", {"The authorization of the operator of the relay, which a master needs.",
                            "L'autorisation de l'op\xC3\xA9rateur du relais, dont un ma\xC3\xAEtre a besoin.",
                            "Die Genehmigung des Betreibers des Relais, die ein Meister braucht.",
                            "L'autorizzazione dell'operatore del rel\xC3\xA8, di cui un maestro ha bisogno.",
                            "La autorizaci\xC3\xB3n del operador del rel\xC3\xA9, que un maestro necesita."}},
            {"card_session", {"The session", "La session", "Die Sitzung", "La sessione", "La sesi\xC3\xB3n"}},
            {"card_loss", {"Validated loss", "Perte valid\xC3\xA9" "e", "Gepr\xC3\xBC" "fter Verlust",
                           "Perdita validata", "P\xC3\xA9rdida validada"}},
            {"card_generation", {"Generation of the dialogues", "G\xC3\xA9n\xC3\xA9ration des dialogues",
                                 "Erzeugung der Dialoge", "Generazione dei dialoghi",
                                 "Generaci\xC3\xB3n de los di\xC3\xA1logos"}},
            {"card_gauges", {"This computer", "Cet ordinateur", "Dieser Rechner", "Questo computer",
                             "Este ordenador"}},
            {"card_events", {"Last events", "Derniers \xC3\xA9v\xC3\xA9nements", "Letzte Ereignisse", "Ultimi eventi",
                             "\xC3\x9Altimos sucesos"}},
            {"no_session_yet", {"No session on this computer: the Master page opens one, the Student page joins one.",
                                "Aucune session sur cet ordinateur : la page Ma\xC3\xAEtre en ouvre une, la page "
                                "\xC3\x89l\xC3\xA8ve en rejoint une.",
                                "Keine Sitzung auf diesem Rechner: die Seite Meister \xC3\xB6" "ffnet eine, die Seite "
                                "Sch\xC3\xBCler tritt einer bei.",
                                "Nessuna sessione su questo computer: la pagina Maestro ne apre una, la pagina "
                                "Allievo ne raggiunge una.",
                                "Ninguna sesi\xC3\xB3n en este ordenador: la p\xC3\xA1gina Maestro abre una, la "
                                "p\xC3\xA1gina Alumno se une a una."}},
            {"pool_at_work", {"students at work", "\xC3\xA9" "l\xC3\xA8ves au travail", "Sch\xC3\xBCler bei der Arbeit",
                "allievi al lavoro", "alumnos trabajando"}},
            {"pool_waiting", {"waiting to join", "en attente d'entr\xC3\xA9" "e", "warten auf Aufnahme",
                "in attesa di ingresso", "esperando entrar"}},
            {"pool_drawn", {"drawn", "tir\xC3\xA9s", "gezogen", "estratti", "sorteados"}},
            {"pool_sent", {"have sent", "ont envoy\xC3\xA9", "haben gesendet", "hanno inviato", "han enviado"}},
            {"label_their_master", {"their master", "leur ma\xC3\xAEtre", "ihr Meister", "il loro maestro",
                "su maestro"}},
            {"label_master", {"master", "ma\xC3\xAEtre", "Meister", "maestro", "maestro"}},
            {"label_here", {"this computer", "cet ordinateur", "dieser Rechner", "questo computer",
                            "este ordenador"}},
            {"word_members", {"members", "membres", "Mitglieder", "membri", "miembros"}},
            {"word_queued", {"sendings waiting", "envois en attente", "wartende Sendungen", "invii in attesa",
                             "env\xC3\xADos en espera"}},
            {"word_iterations", {"iterations", "it\xC3\xA9rations", "Runden", "turni", "turnos"}},
            {"word_accepted", {"accepted", "accept\xC3\xA9" "es", "angenommen", "accettati", "aceptados"}},
            {"word_intensity", {"Computation", "Calcul", "Rechnen", "Calcolo", "C\xC3\xA1lculo"}},
            {"word_processor", {"Processor", "Processeur", "Prozessor", "Processore", "Procesador"}},
            {"word_card", {"Graphics card", "Carte graphique", "Grafikkarte", "Scheda grafica",
                           "Tarjeta gr\xC3\xA1" "fica"}},
            {"word_memory", {"Memory free", "M\xC3\xA9moire libre", "Freier Speicher", "Memoria libera",
                             "Memoria libre"}},
            {"no_loss_yet", {"No iteration has been validated yet.",
                             "Aucune it\xC3\xA9ration n'a encore \xC3\xA9t\xC3\xA9 valid\xC3\xA9" "e.",
                             "Noch wurde keine Runde gepr\xC3\xBC" "ft.",
                             "Nessun turno \xC3\xA8 ancora stato validato.",
                             "Ning\xC3\xBAn turno ha sido validado todav\xC3\xAD" "a."}},
            {"no_generation", {"No generation of dialogues is under way.",
                               "Aucune g\xC3\xA9n\xC3\xA9ration de dialogues n'est en cours.",
                               "Es l\xC3\xA4uft keine Erzeugung von Dialogen.",
                               "Nessuna generazione di dialoghi \xC3\xA8 in corso.",
                               "No hay ninguna generaci\xC3\xB3n de di\xC3\xA1logos en curso."}},
            {"no_events", {"Nothing has happened yet.", "Il ne s'est encore rien pass\xC3\xA9.",
                           "Es ist noch nichts geschehen.", "Non \xC3\xA8 ancora successo nulla.",
                           "Todav\xC3\xAD" "a no ha pasado nada."}},
            {"since_last", {"at the last iteration", "\xC3\xA0 la derni\xC3\xA8re it\xC3\xA9ration",
                            "in der letzten Runde", "all'ultimo turno", "en el \xC3\xBAltimo turno"}},
            {"iteration", {"Iteration", "It\xC3\xA9ration", "Runde", "Turno", "Turno"}},
            {"word_budget", {"Protected participation used",
                "Participation prot\xC3\xA9g\xC3\xA9" "e utilis\xC3\xA9" "e", "Genutzte gesch\xC3\xBCtzte Teilnahme",
                "Partecipazione protetta usata", "Participaci\xC3\xB3n protegida usada"}},
            {"word_transfer", {"Exchanged today", "\xC3\x89" "chang\xC3\xA9 ce jour", "Heute ausgetauscht",
                "Scambiato oggi", "Intercambiado hoy"}},
            {"start_from", {"Model taken up", "Mod\xC3\xA8le repris", "\xC3\x9C" "bernommenes Modell",
                            "Modello ripreso", "Modelo retomado"}},
            {"start_from_hint", {"The parameters.bin of a session exported, of the same architecture; empty, the "
                                 "session starts from nothing.",
                                 "Le parameters.bin d'une session export\xC3\xA9" "e, de la m\xC3\xAAme architecture "
                                 "; vide, la session part de rien.",
                                 "Die Datei parameters.bin einer ausgef\xC3\xBChrten Sitzung derselben Architektur; "
                                 "leer, beginnt die Sitzung bei null.",
                                 "Il parameters.bin di una sessione esportata, della stessa architettura; vuoto, la "
                                 "sessione parte da zero.",
                                 "El parameters.bin de una sesi\xC3\xB3n exportada, de la misma arquitectura; "
                                 "vac\xC3\xADo, la sesi\xC3\xB3n empieza de cero."}},
        };
        const auto it = texts.find(key);
        if (it == texts.end()) return widen(key);
        return widen(it->second[static_cast<size_t>(language())]);
    }

    // ------------------------------------------------------------------------------------------
    // The service.

    // The export alone lets the service act as the client, which writes its files as the administrator.
    bool ask_service(const json& request, json& reply)
    {
        const bool export_request = request["type"].as_string() == "master_export";
        HANDLE pipe = win::open_service_pipe(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE,
            export_request);
        if (pipe == INVALID_HANDLE_VALUE) return false;
        channel ch = handle_channel(pipe, pipe, 1 << 20);
        std::string frame;
        const bool ok = ch.send(request.dump()) && ch.receive(frame);
        CloseHandle(pipe);
        if (!ok) return false;
        reply = json::parse_or_null(frame);
        return reply.is_object();
    }

    std::atomic<bool> ending(false);

    void agent()
    {
        HANDLE pipe = INVALID_HANDLE_VALUE;
        while (!ending)
        {
            if (pipe == INVALID_HANDLE_VALUE)
                pipe = win::open_service_pipe(L"\\\\.\\pipe\\albireo-training-agent", GENERIC_WRITE);
            LASTINPUTINFO input = {};
            input.cbSize = sizeof(input);
            // Without the time of the last input, nothing is reported: the service then counts the session as active.
            if (pipe != INVALID_HANDLE_VALUE && GetLastInputInfo(&input))
            {
                QUERY_USER_NOTIFICATION_STATE state = QUNS_ACCEPTS_NOTIFICATIONS;
                SHQueryUserNotificationState(&state);
                json m = json::object();
                m["type"] = "input";
                m["idle_ms"] = static_cast<long long>(GetTickCount() - input.dwTime);
                m["busy"] = state == QUNS_BUSY || state == QUNS_RUNNING_D3D_FULL_SCREEN ||
                            state == QUNS_PRESENTATION_MODE;
                channel ch = handle_channel(pipe, pipe, 4096);
                if (!ch.send(m.dump()))
                {
                    CloseHandle(pipe);
                    pipe = INVALID_HANDLE_VALUE;
                }
            }
            Sleep(500);
        }
        if (pipe != INVALID_HANDLE_VALUE) CloseHandle(pipe);
    }

    // ------------------------------------------------------------------------------------------
    // The window.

    HWND window = nullptr, text = nullptr, enable_button = nullptr, disable_button = nullptr,
         selftest_button = nullptr;
    std::wstring shown;
    // The page the rail shows, the one the pointer is over, and whether the window waits for it to leave.
    int current_page = tab_state, hovered_page = -1;
    bool tracking_mouse = false;
    HBRUSH card_brush = nullptr;

    const COLORREF color_page = RGB(244, 245, 247);
    const COLORREF color_rail = RGB(238, 240, 244);
    const COLORREF color_card = RGB(255, 255, 255);
    const COLORREF color_edge = RGB(230, 232, 238);
    const COLORREF color_ink = RGB(17, 24, 39);
    const COLORREF color_dim = RGB(91, 101, 119);
    const COLORREF color_master = RGB(255, 176, 59);
    const COLORREF color_student = RGB(96, 165, 255);
    const COLORREF color_good = RGB(47, 163, 96);

    /*
        The rows of the pages: each belongs to one page and to one card of that page, and carries what it
        shows beside its value.  A row keeps a control that holds its text, which the requests read by name:
        a field, a list of values, or, for a switch, a field that stays hidden behind what the window paints.
    */
    enum class row_kind { text, number, choice, folder, file, toggle };
    /*
        The role this computer holds of its infrastructure, which the service tells: the one that leads it
        holds the private half of the identity of the master, every other one the fingerprint it pinned.
        A computer that leads no infrastructure opens no page of a master, since it creates no session,
        and the one that leads it keeps the pages of a student as well, training for its own sessions.
    */
    bool leads = false;

    std::vector<int> shown_tabs()
    {
        std::vector<int> out;
        for (int i = 0; i < tab_count; ++i)
            if (i != tab_master || leads)
                out.push_back(i);
        return out;
    }

    // Where a page sits in the rail, by its rank among the pages shown; -1 for a page not shown.
    int rank_of_tab(int tab)
    {
        const std::vector<int> tabs = shown_tabs();
        for (size_t k = 0; k < tabs.size(); ++k)
            if (tabs[k] == tab) return static_cast<int>(k);
        return -1;
    }

    struct field
    {
        int tab;
        const char* label;
        const char* initial;
        row_kind kind = row_kind::text;
        const char* group = "";     // the heading of the card the row sits in
        const char* unit = "";      // what a number counts, written after it
        const char* values = "";    // the values of a list, separated by semicolons
        bool single = false;        // a folder row that names one folder, not a list of them
        HWND edit = nullptr;        // the control that holds the text of the row
        HWND pick = nullptr;        // the button that opens a folder or turns a switch over
        RECT box = {0, 0, 0, 0};    // the row as it is painted, for the switch it carries
        std::wstring filled;        // the value of the policy last written in the row
    };
    struct action
    {
        int tab;
        const char* label;
        HWND button = nullptr;
    };
    std::vector<field> fields = {
        {tab_data, "included_folders", "", row_kind::folder, "group_documents"},
        {tab_data, "excluded_folders", "", row_kind::folder, "group_documents"},
        {tab_data, "max_file_mb", "64", row_kind::number, "group_documents", "unit_mb"},
        {tab_data, "pseudonymize", "yes", row_kind::toggle, "group_fictive"},
        {tab_data, "import_folder", "", row_kind::folder, "group_fictive", "", "", true},
        {tab_data, "import_pseudonymize", "yes", row_kind::toggle, "group_fictive"},
        // What this computer gives of its documents, and how blurred its updates on them are, in words.
        {tab_data, "local_documents", "yes", row_kind::toggle, "group_protection"},
        {tab_data, "protection", "", row_kind::choice, "group_protection", "", ""},
        // Whether this computer writes the dialogues of a distillation of its master, and the licenses it refuses.
        {tab_data, "teacher_generation", "yes", row_kind::toggle, "group_distillation"},
        {tab_data, "refused_licenses", "", row_kind::text, "group_distillation"},
        {tab_data, "teacher_documents", "yes", row_kind::toggle, "group_distillation"},
        // What a subscription of this computer exchanges with the relay in a day at most (D31), 0 for no bound.
        {tab_data, "daily_transfer_mb", "0", row_kind::number, "group_exchanges", "unit_mb"},
        // The schema of the pool the page shows and acts on, or a new schema of the name given (D23).
        {tab_master, "schema", "", row_kind::choice, "group_session", "", ""},
        {tab_master, "schema_name", "", row_kind::text, "group_session"},
        {tab_master, "title", "Albireo-Training", row_kind::text, "group_session"},
        {tab_master, "architecture", "cygnus-s", row_kind::choice, "group_session", "", ""},
        {tab_master, "objective", "foundation", row_kind::choice, "group_session", "",
            "foundation;distillation;fine_tuning;adapters"},
        {tab_master, "start_from", "", row_kind::file, "group_session", "", "", true},
        // A session of adapters: the model of Albireo it adapts, among those Albireo installed, and their rank.
        {tab_master, "base_model", "-", row_kind::choice, "group_session", "", "-"},
        {tab_master, "adapter_rank", "16", row_kind::number, "group_session"},
        {tab_master, "adapter_exact", "yes", row_kind::toggle, "group_session"},
        {tab_master, "rounds", "40", row_kind::number, "group_rounds", "unit_rounds"},
        {tab_master, "round_minutes", "60", row_kind::number, "group_rounds", "unit_minutes"},
        {tab_master, "min_students", "2", row_kind::number, "group_rounds", "unit_students"},
        {tab_master, "secure_aggregation", "no", row_kind::toggle, "group_rounds"},
        // The contribution, in percent, under which a student drawn three iterations leaves the session (D31).
        {tab_master, "min_contribution", "0", row_kind::number, "group_rounds", "unit_percent"},
        // The computers of the infrastructure, which the service lists: those waiting, those of the session and
        // those set aside.
        {tab_master, "pool_student", "", row_kind::choice, "group_pool", "", ""},
        // The generative models of Albireo, which the service lists: the one chosen joins the teachers.
        {tab_master, "teacher_pick", "", row_kind::choice, "group_distillation", "", ""},
        {tab_master, "teachers", "", row_kind::text, "group_distillation"},
        {tab_master, "dialogues", "500", row_kind::number, "group_distillation", "unit_dialogues"},
        {tab_master, "languages", "fr;en", row_kind::text, "group_distillation"},
        {tab_master, "data_folder", "", row_kind::folder, "group_distillation", "", "", true},
        // A distillation whose students write their dialogues (D25): the rule of their teachers, and the teacher
        // assigned to the student chosen in the pool, which the schema shown lists.
        {tab_master, "students_write", "no", row_kind::toggle, "group_distillation"},
        // They write examples on their documents as well (D30), and the tasks on passages of a generation.
        {tab_master, "students_documents", "no", row_kind::toggle, "group_distillation"},
        {tab_master, "tasks", "summary;explanation;questions", row_kind::text, "group_distillation"},
        {tab_master, "teacher_rule", "draw", row_kind::choice, "group_distillation", "", "draw;assigned"},
        {tab_master, "teacher_assigned", "", row_kind::choice, "group_distillation", "", ""},
        {tab_settings, "relay_url", "https://cydral-technology.eu/api/training/v1/", row_kind::text,
            "group_relay"},
        {tab_settings, "grant", "", row_kind::text, "group_relay"},
        // The identity of the master of the infrastructure: its fingerprint, which this computer pins.
        {tab_settings, "master_fingerprint", "", row_kind::text, "group_identity"},
        // This computer as its master sees it, and whether it asks to join the sessions of its master on its own.
        {tab_student, "computer_name", "", row_kind::text, "group_computer"},
        {tab_student, "available", "yes", row_kind::toggle, "group_computer"},
    };
    std::vector<action> actions = {
        {tab_data, "save_policy"},
        {tab_master, "create"}, {tab_master, "new_version"}, {tab_master, "destroy_schema"},
        {tab_master, "assign"}, {tab_master, "assign_teacher"}, {tab_master, "accept"}, {tab_master, "exclude"},
        {tab_master, "readmit"}, {tab_master, "pause"}, {tab_master, "resume"}, {tab_master, "show_key"},
        {tab_master, "dissolve"},
        {tab_master, "export"}, {tab_master, "purge"}, {tab_master, "generate"},
        {tab_master, "stop_generation"}, {tab_master, "clear_generation"},
        {tab_student, "save_computer"}, {tab_student, "join"}, {tab_student, "leave"}, {tab_student, "inventory"},
        {tab_settings, "save"}, {tab_settings, "lead"}, {tab_settings, "follow"},
    };
    json last_status;

    std::wstring number(double v, const char* unit)
    {
        if (v < 0) return L"-";
        wchar_t b[64];
        swprintf(b, 64, L"%.1f %S", v, unit);
        return b;
    }

    // The dialogues of the distillation of this computer and the generation under way or ended, without its teachers.
    std::wstring distillation_text(const json& d)
    {
        if (!d.is_object())
            return std::wstring();
        std::wstring t = L"\r\n\r\n" + tr("generation") + L": " + std::to_wstring(d["held"].as_int(0)) + L" " +
            tr("held") + L", " + std::to_wstring(d["generated"].as_int(0)) + L" " + tr("generated_count") + L"\r\n";
        if (!d.contains("step"))
            return t;
        const std::string step = d["step"].as_string();
        static const std::vector<std::string> steps = {"preparing", "reading", "downloading", "loading", "generating",
                                                       "done", "stopped", "failed"};
        t += L"  " + (std::find(steps.begin(), steps.end(), step) != steps.end() ? tr("step_" + step) : widen(step));
        if (d["teacher"].as_int(0) > 0)
            t += L", " + tr("teacher_rank") + L" " + std::to_wstring(d["teacher"].as_int()) + L" " + tr("of") + L" " +
                 std::to_wstring(d["teachers"].as_int());
        if (step == "downloading" && d.contains("download_percent"))
            t += L", " + std::to_wstring(d["download_percent"].as_int(0)) + L" %";
        t += L"\r\n";
        const json& c = d["counts"];
        if (c.is_object())
            t += L"  " + tr("kept") + L" " + std::to_wstring(c["kept"].as_int(0)) + L" " + tr("of") + L" " +
                 std::to_wstring(d["target"].as_int(0)) + L", " + tr("questions") + L" " +
                 std::to_wstring(c["questions"].as_int(0)) + L", " + tr("refused") + L" " +
                 widen(c["rejected"].dump()) + L"\r\n";
        if (d.contains("error"))
            t += L"  " + tr("error_label") + L": " + widen(d["error"].as_string()) + L"\r\n";
        return t;
    }

    // A text of the window with its marks replaced by their values.
    std::wstring say(const char* key, std::initializer_list<std::pair<const wchar_t*, std::wstring>> values)
    {
        // The marks of the text replaced in one pass: a value that holds a mark stays as it is.
        const std::wstring text = tr(key);
        std::wstring out;
        for (size_t i = 0; i < text.size();)
        {
            bool replaced = false;
            for (const auto& v : values)
            {
                const size_t n = std::wcslen(v.first);
                if (text.compare(i, n, v.first) == 0)
                {
                    out += v.second;
                    i += n;
                    replaced = true;
                    break;
                }
            }
            if (!replaced)
                out += text[i++];
        }
        return out;
    }

    // Why a session or a subscription ended, in words where the window has them, as the service says it otherwise.
    std::wstring end_words(const std::string& reason)
    {
        static const std::set<std::string> told = {"objective_reached", "excluded", "master_stopped", "student_left",
            "policy_changed", "privacy_budget", "converged", "time_limit", "moved", "inactive", "harmful_updates"};
        return told.count(reason) ? tr(("end_" + reason).c_str()) : widen(reason.empty() ? std::string("-") : reason);
    }

    // The session of the pool the page of the master shows (below).
    const json& shown_master(const json& roles);
    std::wstring teacher_words(const std::string& model);
    // The tasks of a generation as the language of the window names them (below).
    std::wstring task_words(const json& tasks);

    std::wstring tab_text(int tab, const json& s)
    {
        std::wstring t;
        if (!s.is_object() || !s.contains("compute")) return tr("no_service");
        if (tab == 0)
        {
            t = s["compute"].as_bool() ? tr("computing") : (s["enabled"].as_bool() ? tr("paused") : tr("disabled"));
            t += L"\r\n\r\n";
            const json& reasons = s["reasons"];
            if (!s["compute"].as_bool())
            {
                if (reasons.size() == 0) t += tr("waiting") + L"\r\n";
                else
                {
                    t += tr("reasons") + L":\r\n";
                    for (const json& r : reasons.elements()) t += L"  - " + tr(r.as_string()) + L"\r\n";
                }
            }
            const json& r = s["readings"];
            t += L"\r\n" + tr("cap") + L": " + std::to_wstring(s["cpu_cap"].as_int()) + L" %\r\n";
            t += L"CPU: " + number(r["cpu_celsius"].as_double(-1), "C") + L"   GPU: " +
                 number(r["gpu_celsius"].as_double(-1), "C") + L"\r\n";
            t += L"Memory: " + number(r["memory_available"].as_double(-1) * 100, "%") + L"\r\n";
            const double other_gpu = r["other_gpu"].as_double(-1);
            t += tr("other_gpu_use") + L": " + number(other_gpu < 0 ? -1 : other_gpu * 100, "%") + L"\r\n";
            // The updates of the component: the version installing, or the one ready to install, and what went wrong.
            const json& u = s["update"];
            if (u.contains("installing"))
                t += L"\r\n" + say("update_installing", {{L"{v}", widen(u["installing"].as_string())}}) + L"\r\n";
            else if (u.contains("staged"))
                t += L"\r\n" + say(u["automatic"].as_bool(false) ? "update_ready" : "update_ready_menu",
                    {{L"{v}", widen(u["staged"].as_string())}}) + L"\r\n";
            if (!u["install_error"].as_string().empty())
                t += L"\r\n" + tr("update_error") + L": " + widen(u["install_error"].as_string()) + L"\r\n";
            if (!u["error"].as_string().empty())
                t += L"\r\n" + tr("update_error") + L": " + widen(u["error"].as_string()) + L"\r\n";
        }
        else if (tab == 1)
        {
            t = tr("folder") + L": " + widen(s["workspace"].as_string()) + L"\r\n";
            t += tr("budget") + L": " + number(s["budget"].as_double() / (1 << 30), "GiB") + L"\r\n";
            t += tr("reserve") + L": " + number(s["reserve"].as_double() / (1 << 30), "GiB") + L"\r\n";
        }
        else if (tab == 2)
        {
            for (const auto& kv : s["resources"].items())
                t += widen(kv.first) + L": " + widen(kv.second.dump()) + L"\r\n";
        }
        else if (tab == tab_master || tab == tab_student || tab == tab_observation)
        {
            const json& roles = s["roles"];
            if (!roles.is_object())
                return tr("roles_off") + (tab == tab_master ? distillation_text(s["distillation"]) : std::wstring());
            if (tab == tab_master)
            {
                const json& m = shown_master(roles);
                if (!m.is_object() || !m.contains("session"))
                    return tr("no_master") + distillation_text(s["distillation"]);
                // The schema of the pool the page shows, and its version.
                t += say("say_schema", {{L"{s}", widen(m["schema"].as_string())},
                    {L"{n}", std::to_wstring(m["version"].as_int(1))}}) + L"\r\n";
                // The session in sentences: where it stands, who takes part, how the model goes, what went wrong.
                const std::wstring title = widen(m["title"].as_string());
                const std::wstring r = std::to_wstring(m["rounds"].as_int(0));
                const std::wstring n = std::to_wstring(m["rounds_planned"].as_int(0));
                if (!m["created"].as_bool(false))
                    t += say("say_preparing", {{L"{t}", title}});
                else if (m["ended"].as_bool(false) || m["closed"].as_bool(false))
                    t += say("say_ended", {{L"{t}", title}, {L"{r}", r},
                        {L"{e}", end_words(m["end_reason"].as_string())}});
                else if (m["paused"].as_bool(false))
                    t += say("say_paused", {{L"{t}", title}, {L"{r}", r}, {L"{n}", n}});
                else
                    t += say("say_running", {{L"{t}", title}, {L"{r}", r}, {L"{n}", n}});
                if (m.contains("base_model"))
                    t += L"\r\n" + say("say_adapters", {{L"{k}", std::to_wstring(m["rank"].as_int(0))},
                        {L"{b}", widen(m["base_model"].as_string())}});
                // The teachers of a distillation whose students write their dialogues, as the catalog of this Albireo
                // names them.
                if (m["teachers"].size() > 0)
                {
                    t += L"\r\n" + say("say_master_teachers", {{L"{d}",
                        std::to_wstring(m["generation"]["dialogues"].as_int(0))}, {L"{r}",
                        tr(m["teacher_rule"].as_string() == "assigned" ? "rule_assigned" : "rule_draw")}});
                    // On their documents as well (D30), with the tasks on passages of the session.
                    if (m["generation"]["documents"].as_bool(false))
                        t += L"\r\n" + say("say_master_documents", {{L"{t}", task_words(m["generation"]["tasks"])}});
                    long long k = 0;
                    for (const json& teacher : m["teachers"].elements())
                        t += L"\r\n   " + std::to_wstring(++k) + L". " + teacher_words(teacher["model"].as_string());
                }
                t += L"\r\n" + say("say_people", {{L"{m}", std::to_wstring(m["members"].as_int(0))},
                    {L"{p}", std::to_wstring(m["pending_count"].as_int(static_cast<long long>(m["pending"].size())))}});
                // The last loss a round validated, which a round without one leaves to the rounds before.
                const json& rounds = m["last_rounds"];
                for (size_t k = rounds.size(); k > 0; --k)
                    if (rounds[k - 1].contains("validated"))
                    {
                        t += L"\r\n" + say("say_last_loss",
                            {{L"{l}", widen(ui::format_decimal(rounds[k - 1]["validated"].as_double(), 4))}});
                        break;
                    }
                const std::string trouble = m["create_error"].as_string().empty() ? m["last_error"].as_string() :
                    m["create_error"].as_string();
                if (!trouble.empty())
                    t += L"\r\n" + say("say_trouble", {{L"{e}", widen(trouble)}});
                t += L"\r\n";
                t += distillation_text(s["distillation"]);
            }
            else if (tab == tab_student)
            {
                if (roles.contains("student"))
                {
                    // The subscription in a sentence: joined, waiting for its master, a member, or leaving.
                    const json& st = roles["student"];
                    const std::wstring title = widen(st["title"].as_string());
                    if (st["leaving"].as_bool(false) || st.contains("ending"))
                        t += say("say_leaving", {{L"{t}", title}});
                    else if (st["accepted"].as_bool(false))
                        t += say("say_member", {{L"{t}", title}, {L"{r}", std::to_wstring(st["round"].as_int(0))},
                            {L"{d}", std::to_wstring(std::max<long long>(0, st["corpus_documents"].as_int(0)))}});
                    else if (st["subscribed"].as_bool(false))
                        t += say("say_waiting", {{L"{t}", title}});
                    else
                        t += say("say_joined", {{L"{t}", title}});
                    if (st.contains("base_model"))
                        t += L"\r\n" + say("say_student_adapters", {{L"{b}", widen(st["base_model"].as_string())}});
                    // A distillation whose students write their dialogues: the task of the master, the teacher of this
                    // computer as its own Albireo names it, and where the writing stands.
                    if (st["teacher"].is_object())
                    {
                        const json& g = st["generation"];
                        const json& te = st["teacher"];
                        std::wstring languages;
                        for (const json& l : g["languages"].elements())
                            languages += (languages.empty() ? L"" : L", ") + widen(l.as_string());
                        t += L"\r\n" + say("say_student_task", {{L"{n}", std::to_wstring(g["dialogues"].as_int(0))},
                            {L"{l}", languages}});
                        if (g["documents"].as_bool(false))
                            t += L"\r\n" + say("say_student_documents", {{L"{t}", task_words(g["tasks"])}});
                        const std::string name = te["name"].as_string().empty() ? te["model"].as_string() :
                            te["name"].as_string();
                        if (!name.empty())
                            t += L"\r\n" + say("say_student_teacher", {{L"{t}", widen(name)},
                                {L"{p}", widen(te["publisher"].as_string().empty() ? std::string("-") :
                                    te["publisher"].as_string())},
                                {L"{c}", widen(te["license"].as_string().empty() ? std::string("-") :
                                    te["license"].as_string())}});
                        const std::string state = te["state"].as_string();
                        const std::wstring count = std::to_wstring(te["dialogues"].as_int(0));
                        if (state == "generating" || state == "ready")
                            t += L"\r\n" + say(("say_teacher_" + state).c_str(), {{L"{d}", count}});
                        else if (state == "unavailable")
                            t += L"\r\n" + say("say_teacher_unavailable", {{L"{r}",
                                tr(("reason_" + te["reason"].as_string()).c_str())}});
                        else
                            t += L"\r\n" + tr("say_teacher_waiting");
                    }
                    if (!st["last_error"].as_string().empty() && st["accepted"].as_bool(false))
                        t += L"\r\n" + say("say_trouble", {{L"{e}", widen(st["last_error"].as_string())}});
                    t += L"\r\n";
                }
                else
                    t = tr("no_student") + L"\r\n";
                if (roles.contains("last_student"))
                    t += say("say_last", {{L"{t}", widen(roles["last_student"]["title"].as_string())},
                        {L"{e}", end_words(roles["last_student"]["end_reason"].as_string())}}) + L"\r\n";
                // This computer as its master sees it, and what its last look for a session found.
                const json& computer = roles["role"]["computer"];
                if (computer.is_object())
                {
                    const std::string name = computer["name"].as_string();
                    t += say("say_computer", {{L"{n}", widen(name.empty() ? std::string("-") : name)},
                        {L"{f}", widen(computer["fingerprint"].as_string().substr(0, 16))}}) + L"\r\n";
                    const std::string look = computer["look"].as_string();
                    t += !computer["available"].as_bool(true) ? tr("say_asked_only") : look.empty() ?
                        tr("say_on_its_own_alone") : say("say_on_its_own", {{L"{l}", widen(look)}});
                    t += L"\r\n";
                }
            }
            else
            {
                // The loop as it stands, then the last actions of the roles.
                if (roles.contains("master"))
                {
                    const json& m = roles["master"];
                    t += L"Master: iteration " + std::to_wstring(m["rounds"].as_int()) + L" of " +
                         std::to_wstring(m["rounds_planned"].as_int()) + L", " +
                         std::to_wstring(m["members"].as_int()) + L" members, " +
                         std::to_wstring(m["queued"].as_int()) + L" sendings waiting\r\n";
                }
                if (roles.contains("student"))
                {
                    const json& st = roles["student"];
                    t += L"Student: iteration " + std::to_wstring(st["round"].as_int()) +
                         (st.contains("local_loss") ? L", loss " + std::to_wstring(st["local_loss"].as_double()) :
                          std::wstring()) + L", " + std::to_wstring(st["corpus_documents"].as_int()) +
                         L" documents\r\n";
                }
                t += L"\r\n";
                const json& events = roles["events"];
                for (size_t k = events.size(); k > 0; --k)
                    t += widen(events[k - 1].as_string()) + L"\r\n";
            }
        }
        else if (tab == tab_settings)
        {
            const json& r = s["relay"];
            t = tr("relay_url") + L": " + widen(r["url"].as_string()) + L"\r\n";
            t += tr("grant") + L": " + (r["grant"].is_object() ? widen(r["grant"].dump()) : std::wstring(L"-")) +
                 L"\r\n";
            const json& roles = s["roles"];
            if (roles.is_object() && roles.contains("installations"))
                t += L"\r\n" + tr("installation") + L":\r\n  " +
                     widen(roles["installations"]["master"].as_string()) + L"\r\n";
            else
                t += L"\r\n" + tr("roles_off") + L"\r\n";
        }
        else if (tab == tab_data)
        {
            // The policy of the computer, then what the inventory of the subscription found.
            const json& p = s["policy"];
            for (const auto& kv : p.items())
                t += widen(kv.first) + L": " + widen(kv.second.dump()) + L"\r\n";
            const json& roles = s["roles"];
            if (roles.is_object() && roles.contains("student"))
                t += L"\r\n" + tr("frozen") + L"\r\ncorpus: " +
                     std::to_wstring(roles["student"]["corpus_documents"].as_int(-1)) + L" documents" +
                     (s["inventory_running"].as_bool() ? L" (inventory running)" : L"") + L"\r\n";
        }
        return t;
    }

    std::wstring field_text(const char* label)
    {
        for (const field& f : fields)
            if (std::string(f.label) == label && f.edit)
            {
                const int n = GetWindowTextLengthW(f.edit);
                std::wstring w(static_cast<size_t>(n) + 1, L'\0');
                GetWindowTextW(f.edit, &w[0], n + 1);
                w.resize(static_cast<size_t>(n));
                return w;
            }
        return std::wstring();
    }

    long long field_number(const char* label, long long fallback)
    {
        // The spaces around the number are left out; anything else that is no whole number gives the fallback.
        std::wstring w = field_text(label);
        const size_t first = w.find_first_not_of(L" \t");
        const size_t last = w.find_last_not_of(L" \t");
        w = first == std::wstring::npos ? std::wstring() : w.substr(first, last - first + 1);
        wchar_t* end = nullptr;
        errno = 0;
        const long long v = std::wcstoll(w.c_str(), &end, 10);
        return end && *end == L'\0' && !w.empty() && errno == 0 ? v : fallback;
    }

    void show_tab_controls(int tab)
    {
        for (const field& f : fields)
        {
            // A switch is painted by the window: the field that holds its value stays hidden.
            const bool shown_here = f.tab == tab && f.kind != row_kind::toggle;
            ShowWindow(f.edit, shown_here ? SW_SHOW : SW_HIDE);
            if (f.pick) ShowWindow(f.pick, f.tab == tab ? SW_SHOW : SW_HIDE);
        }
        for (const action& a : actions)
            ShowWindow(a.button, a.tab == tab ? SW_SHOW : SW_HIDE);
    }

    // The fields of the Data tab take the current policy when the tab or the window is shown and whenever the
    // policy changes; the folders reach the accounts of administrators alone (folders_known). The elevated copy
    // saves only over the policy the window read (policy_read, its fingerprint).
    bool policy_filled = false, folders_known = false;
    std::string policy_read;

    // A field the administrator changed keeps the change while the policy keeps the value it had when the field was
    // filled; it takes the value of the policy again once that value changed (another administrator saved it), and
    // counts as unchanged once it holds that value (its change saved).
    void set_field(const char* label, const std::wstring& value)
    {
        for (field& f : fields)
        {
            if (std::string(f.label) != label || !f.edit)
                continue;
            if (f.kind == row_kind::choice)
            {
                SendMessageW(f.edit, CB_SELECTSTRING, static_cast<WPARAM>(-1),
                    reinterpret_cast<LPARAM>(value.c_str()));
                f.filled = value;
                continue;
            }
            if (SendMessageW(f.edit, EM_GETMODIFY, 0, 0))
            {
                const int length = GetWindowTextLengthW(f.edit);
                std::wstring text(static_cast<size_t>(length) + 1, L'\0');
                text.resize(static_cast<size_t>(GetWindowTextW(f.edit, &text[0], length + 1)));
                if (text != value && value == f.filled)
                    continue;
            }
            SetWindowTextW(f.edit, value.c_str());
            SendMessageW(f.edit, EM_SETMODIFY, FALSE, 0);
            f.filled = value;
        }
    }

    /*
        The architectures the service says it holds, in the list of the page of the master: a component
        built without one of them does not offer it, and the choice already made is kept when it stays.
    */
    void fill_architectures(const json& forms)
    {
        if (!forms.is_array() || forms.size() == 0) return;
        for (field& f : fields)
        {
            if (std::string(f.label) != "architecture" || !f.edit) continue;
            std::wstring listed;
            for (const json& a : forms.elements())
                listed += (listed.empty() ? L"" : L";") + widen(a.as_string());
            if (listed == f.filled) return;
            const std::wstring chosen = field_text(f.label);
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (const json& a : forms.elements())
                SendMessageW(f.edit, CB_ADDSTRING, 0,
                    reinterpret_cast<LPARAM>(widen(a.as_string()).c_str()));
            if (SendMessageW(f.edit, CB_SELECTSTRING, static_cast<WPARAM>(-1),
                    reinterpret_cast<LPARAM>(chosen.c_str())) == CB_ERR)
                SendMessageW(f.edit, CB_SETCURSEL, 0, 0);
            f.filled = listed;
            return;
        }
    }

    /*
        The sessions of the pool in the list of schemas, in its order, the default schema first, then a last
        entry for a new schema; the choice made stays on its session while the list moves.
    */
    std::vector<std::string> schema_choices;

    std::string selected_schema()
    {
        for (const field& f : fields)
            if (std::string(f.label) == "schema" && f.edit)
            {
                const LRESULT at = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
                if (at >= 0 && static_cast<size_t>(at) < schema_choices.size())
                    return schema_choices[static_cast<size_t>(at)];
            }
        return std::string();
    }

    // The session of the pool the page shows: the schema chosen, or else the current one of the default schema.
    const json& shown_master(const json& roles)
    {
        const std::string chosen = selected_schema();
        if (!chosen.empty())
            for (const json& s : roles["schemas"].elements())
                if (s["session"].as_string() == chosen)
                    return s;
        // The current session of the default schema, or else the first session of a pool without one.
        if (roles.contains("master"))
            return roles["master"];
        for (const json& s : roles["schemas"].elements())
            return s;
        return roles["master"];
    }

    void fill_schemas(const json& roles)
    {
        std::vector<std::string> list;
        std::vector<std::wstring> lines;
        const auto add = [&](const json& s) {
            std::wstring line = widen(s["schema"].as_string()) + L"   " +
                say("schema_version", {{L"{n}", std::to_wstring(s["version"].as_int(1))}});
            if (s["default"].as_bool(false))
                line += L"   (" + tr("schema_default") + L")";
            if (s["ended"].as_bool(false) || s["closed"].as_bool(false))
                line += L"   - " + end_words(s["end_reason"].as_string());
            list.push_back(s["session"].as_string());
            lines.push_back(line);
        };
        for (const json& s : roles["schemas"].elements())
            if (s["default"].as_bool(false))
                add(s);
        for (const json& s : roles["schemas"].elements())
            if (!s["default"].as_bool(false))
                add(s);
        list.push_back(std::string());
        lines.push_back(tr("schema_new"));
        // The lines and the sessions they stand for: two schemas that read the same fill the list again when either
        // changes, and the choice follows its session.
        std::wstring listed;
        for (size_t i = 0; i < lines.size(); ++i)
            listed += lines[i] + L"\t" + widen(list[i]) + L"\n";
        for (field& f : fields)
        {
            if (std::string(f.label) != "schema" || !f.edit || listed == f.filled)
                continue;
            const std::string chosen = selected_schema();
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            size_t at = 0;
            for (size_t i = 0; i < lines.size(); ++i)
            {
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lines[i].c_str()));
                if (!chosen.empty() && list[i] == chosen)
                    at = i;
            }
            SendMessageW(f.edit, CB_SETCURSEL, at, 0);
            f.filled = listed;
        }
        schema_choices = list;
    }

    /*
        The computers of the list of the page of the master, in its order: those that wait for their master and
        those that take part, schema by schema, the default one first, then those set aside, each with the key of
        its request or membership, where it stands and the schema it is in. The list does not follow the schema
        chosen above it, which is where an assignment sends the computer chosen: the choice made stays on its
        computer while the list moves.
    */
    struct pool_choice
    {
        std::string key, identity, state, name, session;
    };
    std::vector<pool_choice> pool_choices;

    void fill_pool(const json& roles)
    {
        std::vector<pool_choice> list;
        std::vector<std::wstring> lines;
        const auto add = [&](const json& who, const std::string& key, const std::string& state, const json& schema) {
            pool_choice c;
            c.key = key;
            c.identity = who["identity"].as_string();
            c.state = state;
            c.session = schema["session"].as_string();
            for (const pool_choice& known : list)
                if (!c.identity.empty() && known.identity == c.identity)
                    return;
            const std::string name = who["name"].as_string();
            c.name = name;
            std::wstring line = widen(name.empty() ? std::string("-") : name) + L"   " +
                widen(c.identity.substr(0, 16)) + L"   " + tr(("state_" + state).c_str());
            if (!c.session.empty())
                line += L"   " + widen(schema["schema"].as_string()) + L" " +
                    say("schema_version", {{L"{n}", std::to_wstring(schema["version"].as_int(1))}});
            // In a distillation whose students write their dialogues: its teacher, and where its writing stands.
            if (who.contains("teacher"))
            {
                const long long rank = who["teacher"].as_int(-1);
                line += L"   " + say("say_pool_teacher", {{L"{t}", rank < 0 ? tr("teacher_draw") :
                    std::to_wstring(rank + 1)}});
                const std::string state = who["teacher_state"].as_string();
                const std::wstring count = std::to_wstring(who["teacher_dialogues"].as_int(0));
                if (state == "generating" || state == "ready")
                    line += L" " + say(("pool_teacher_" + state).c_str(), {{L"{d}", count}});
                else if (state == "unavailable")
                    line += L" " + say("pool_teacher_unavailable", {{L"{r}",
                        tr(("reason_" + who["teacher_reason"].as_string()).c_str())}});
            }
            // Its contribution (D31), once an iteration drew it: the score, and the iterations it stands on.
            const json& contribution = who["contribution"];
            const long long drawn = contribution["drawn"].as_int(0);
            if (drawn > 0)
            {
                const double score = std::max(0.0, std::min(1.0, contribution["score"].as_double(1)));
                line += L"   " + say("say_pool_contribution", {
                    {L"{s}", std::to_wstring(static_cast<int>(std::lround(100 * score)))},
                    {L"{n}", std::to_wstring(drawn)}});
            }
            lines.push_back(line);
            list.push_back(c);
        };
        std::set<std::string> assigned_before;
        for (const json& k : roles["students"].elements())
            if (k["assigned"].as_bool(false))
                assigned_before.insert(k["identity"].as_string());
        std::vector<const json*> schemas;
        for (const json& s : roles["schemas"].elements())
            if (s["default"].as_bool(false))
                schemas.push_back(&s);
        for (const json& s : roles["schemas"].elements())
            if (!s["default"].as_bool(false))
                schemas.push_back(&s);
        for (const json* s : schemas)
            for (const json& p : (*s)["pending"].elements())
                add(p, p["key"].as_string(), assigned_before.count(p["identity"].as_string()) ? "returning" :
                    "waiting", *s);
        for (const json* s : schemas)
            for (const json& p : (*s)["pool"].elements())
                add(p, p["key"].as_string(), p["leaving"].as_bool(false) ? "leaving" :
                    p["joining"].as_bool(false) ? "joining" : "assigned", *s);
        for (const json& k : roles["students"].elements())
            if (k["excluded"].as_bool(false))
                add(k, std::string(), "excluded", json());
        // A name several computers give, which their fingerprints tell apart.
        for (size_t i = 0; i < list.size(); ++i)
            for (size_t j = 0; j < list.size(); ++j)
                if (i != j && !list[i].name.empty() && list[i].name == list[j].name)
                {
                    lines[i] += L"   (" + tr("same_name") + L")";
                    break;
                }
        // The lines and what they stand for: the same text for another computer or another key fills the list again.
        std::wstring listed;
        for (size_t i = 0; i < lines.size(); ++i)
            listed += lines[i] + L"\t" + widen(list[i].key + list[i].identity) + L"\n";
        for (field& f : fields)
        {
            if (std::string(f.label) != "pool_student" || !f.edit || listed == f.filled)
                continue;
            const LRESULT at = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
            const std::string chosen = at >= 0 && static_cast<size_t>(at) < pool_choices.size() ?
                pool_choices[static_cast<size_t>(at)].identity : std::string();
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (size_t i = 0; i < lines.size(); ++i)
            {
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lines[i].c_str()));
                if (!chosen.empty() && list[i].identity == chosen)
                    SendMessageW(f.edit, CB_SETCURSEL, i, 0);
            }
            f.filled = listed;
        }
        pool_choices = list;
    }

    const pool_choice* chosen_student()
    {
        for (const field& f : fields)
            if (std::string(f.label) == "pool_student" && f.edit)
            {
                const LRESULT at = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
                if (at >= 0 && static_cast<size_t>(at) < pool_choices.size())
                    return &pool_choices[static_cast<size_t>(at)];
            }
        return nullptr;
    }

    // The name a teacher has in the catalog of the Albireo of this computer, with its publisher and its license, or
    // its identifier when the catalog does not list it.
    std::wstring teacher_words(const std::string& model)
    {
        for (const json& m : last_status["albireo_models"].elements())
            if (m["id"].as_string() == model)
            {
                std::wstring w = widen(m["name"].as_string().empty() ? model : m["name"].as_string());
                if (!m["publisher"].as_string().empty())
                    w += L", " + widen(m["publisher"].as_string());
                if (!m["license"].as_string().empty())
                    w += L", " + widen(m["license"].as_string());
                return w;
            }
        return widen(model);
    }

    /*
        The teachers of the schema shown, for the assignment of the student chosen in the pool: the draw first, then
        each teacher of the list by its rank and its name. A list is written again only when the teachers change.
    */
    void fill_teachers(const json& roles)
    {
        std::vector<std::wstring> lines = {tr("teacher_draw")};
        const json& m = shown_master(roles);
        long long k = 0;
        for (const json& t : m["teachers"].elements())
            lines.push_back(std::to_wstring(++k) + L". " + teacher_words(t["model"].as_string()));
        std::wstring listed;
        for (const std::wstring& line : lines)
            listed += line + L"\n";
        for (field& f : fields)
        {
            if (std::string(f.label) != "teacher_assigned" || !f.edit || listed == f.filled)
                continue;
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (const std::wstring& line : lines)
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(line.c_str()));
            f.filled = listed;
        }
    }

    // The rank of the teacher chosen for the assignment, -1 for the draw, -2 for none chosen.
    long long chosen_teacher()
    {
        for (const field& f : fields)
            if (std::string(f.label) == "teacher_assigned" && f.edit)
            {
                const LRESULT at = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
                return at < 0 ? -2 : static_cast<long long>(at) - 1;
            }
        return -2;
    }

    // The name and the participation of this computer, written again only when the service changes them.
    std::string computer_read;

    /*
        The protection of the documents of this computer in four words (core/policy.h), the level whose floor of
        noise and bound of the budget the policy holds; values of no level are shown as such after the four words,
        and a saving that leaves the list where it was keeps them.
    */
    int protection_read = 0;

    void show_protection(HWND list, double noise_floor, double max_epsilon)
    {
        protection_read = protection_level_of(noise_floor, max_epsilon);
        while (SendMessageW(list, CB_GETCOUNT, 0, 0) > protection_level_count)
            SendMessageW(list, CB_DELETESTRING, protection_level_count, 0);
        if (protection_read < 0)
        {
            const std::wstring own = say("protection_own", {{L"{n}", widen(ui::format_decimal(noise_floor, 2))},
                {L"{e}", max_epsilon > 0 ? widen(ui::format_decimal(max_epsilon, 2)) : std::wstring(L"-")}});
            SendMessageW(list, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(own.c_str()));
        }
        SendMessageW(list, CB_SETCURSEL, static_cast<WPARAM>(protection_read < 0 ? protection_level_count :
            protection_read), 0);
    }

    void fill_policy_fields(const json& p)
    {
        if (!p.is_object() || !p.contains("pseudonymize"))
            return;
        const auto joined = [](const json& list) {
            std::wstring w;
            for (const json& item : list.elements())
                w += (w.empty() ? L"" : L"; ") + widen(item.as_string());
            return w;
        };
        folders_known = p["included_folders"].is_array() && p["excluded_folders"].is_array();
        if (folders_known)
        {
            set_field("included_folders", joined(p["included_folders"]));
            set_field("excluded_folders", joined(p["excluded_folders"]));
            set_field("import_folder", widen(p["import_folder"].as_string()));
        }
        set_field("max_file_mb", std::to_wstring(p["max_file_mb"].as_int(64)));
        set_field("pseudonymize", p["pseudonymize"].as_bool(true) ? L"yes" : L"no");
        set_field("import_pseudonymize", p["import_pseudonymize"].as_bool(true) ? L"yes" : L"no");
        set_field("local_documents", p["local_documents"].as_bool(true) ? L"yes" : L"no");
        set_field("teacher_generation", p["teacher_generation"].as_bool(true) ? L"yes" : L"no");
        set_field("refused_licenses", joined(p["refused_licenses"]));
        set_field("teacher_documents", p["teacher_documents"].as_bool(true) ? L"yes" : L"no");
        set_field("daily_transfer_mb", std::to_wstring(p["daily_transfer_mb"].as_int(0)));
        for (field& f : fields)
            if (std::string(f.label) == "protection" && f.edit)
                show_protection(f.edit, p["noise_floor"].as_double(0), p["max_epsilon"].as_double(0));
        policy_read = sha256_hex(p.dump());
        policy_filled = true;
    }

    void select_page(HWND h, int which);
    void fill_models(const json& models);

    void refresh()
    {
        if (!window || !IsWindowVisible(window)) return;
        json reply, request = json::object();
        request["type"] = "status";
        if (!ask_service(request, reply)) reply = json();
        last_status = reply;
        // Read through a constant: a member read adds nothing to the status, which stays as the service gave it.
        const json& s = last_status;
        /*
            The role this computer holds: a computer that stops leading its infrastructure, or that pinned
            a master after leading none, loses or gains the page of the master between two readings, and
            the page shown gives way when it is the one that goes.
        */
        const bool led = s["roles"]["role"]["master"].as_bool(false);
        if (led != leads)
        {
            leads = led;
            if (current_page == tab_master && !leads)
                select_page(window, tab_state);
            show_tab_controls(current_page);
            RECT all = {0, 0, 10000, 10000};
            InvalidateRect(window, &all, FALSE);
        }
        if (!policy_filled || (s["policy"].is_object() && sha256_hex(s["policy"].dump()) != policy_read))
            fill_policy_fields(s["policy"]);
        fill_architectures(s["roles"]["architectures"]);
        fill_schemas(s["roles"]);
        fill_pool(s["roles"]);
        fill_models(s["albireo_models"]);
        fill_teachers(s["roles"]);
        const json& computer = s["roles"]["role"]["computer"];
        if (computer.is_object() && computer.dump() != computer_read)
        {
            set_field("computer_name", widen(computer["name"].as_string()));
            set_field("available", computer["available"].as_bool(true) ? L"yes" : L"no");
            computer_read = computer.dump();
        }
        const std::wstring t = tab_text(current_page, s);
        if (t != shown)
        {
            SetWindowTextW(text, t.c_str());
            shown = t;
        }
    }

    void admin(const wchar_t* what)
    {
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.lpVerb = L"runas";
        const std::wstring exe = widen(executable_path());
        info.lpFile = exe.c_str();
        const std::wstring params = std::wstring(L"--admin ") + what;
        info.lpParameters = params.c_str();
        info.nShow = SW_HIDE;
        ShellExecuteExW(&info);
    }

    // Requests of the roles, which need the rights of an administrator: an elevated copy of the program reads them
    // from a pipe of this process, which SYSTEM and the elevated administrators alone open, once this process
    // checked that the client is the copy it started; it shows them, sends them once confirmed, and shows their
    // answers. Nothing of them reaches a command line, which the logs of the creation of processes keep.
    void elevated(const json& requests)
    {
        const std::wstring name = L"\\\\.\\pipe\\albireo-training-elevated-" + widen(to_hex(random_bytes(16)));
        SECURITY_ATTRIBUTES sa = {};
        sa.nLength = sizeof(sa);
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;GA;;;SY)(A;;GA;;;BA)", SDDL_REVISION_1, &sd,
                nullptr))
            return;
        sa.lpSecurityDescriptor = sd;
        HANDLE pipe = CreateNamedPipeW(name.c_str(), PIPE_ACCESS_OUTBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE |
            FILE_FLAG_OVERLAPPED, PIPE_TYPE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 1 << 20, 0, 0, &sa);
        LocalFree(sd);
        if (pipe == INVALID_HANDLE_VALUE)
            return;
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.fMask = SEE_MASK_NOCLOSEPROCESS;
        info.lpVerb = L"runas";
        const std::wstring exe = widen(executable_path());
        info.lpFile = exe.c_str();
        const std::wstring params = L"--admin -pipe " + name;
        info.lpParameters = params.c_str();
        info.nShow = SW_HIDE;
        if (!ShellExecuteExW(&info) || !info.hProcess)
        {
            CloseHandle(pipe);
            return;
        }
        OVERLAPPED ov = {};
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        bool connected = ConnectNamedPipe(pipe, &ov) != FALSE || GetLastError() == ERROR_PIPE_CONNECTED;
        if (!connected && GetLastError() == ERROR_IO_PENDING)
        {
            // The copy connects at once, or ended without connecting.
            const HANDLE waits[2] = {ov.hEvent, info.hProcess};
            DWORD unused = 0;
            connected = WaitForMultipleObjects(2, waits, FALSE, 60000) == WAIT_OBJECT_0 &&
                GetOverlappedResult(pipe, &ov, &unused, FALSE);
            if (!connected)
                CancelIo(pipe);
        }
        ULONG client = 0;
        if (connected && GetNamedPipeClientProcessId(pipe, &client) && client == GetProcessId(info.hProcess))
        {
            const std::string payload = requests.dump();
            OVERLAPPED wov = {};
            wov.hEvent = ov.hEvent;
            ResetEvent(ov.hEvent);
            DWORD written = 0;
            if (!WriteFile(pipe, payload.data(), static_cast<DWORD>(payload.size()), &written, &wov) &&
                    GetLastError() == ERROR_IO_PENDING &&
                    (WaitForSingleObject(ov.hEvent, 60000) != WAIT_OBJECT_0 ||
                     !GetOverlappedResult(pipe, &wov, &written, FALSE)))
                CancelIo(pipe);
            FlushFileBuffers(pipe);
        }
        CloseHandle(ov.hEvent);
        CloseHandle(pipe);
        CloseHandle(info.hProcess);
    }

    // The items of a list typed in a field, separated by semicolons, without their spaces around.
    std::vector<std::wstring> typed_list(const std::wstring& w)
    {
        std::vector<std::wstring> items;
        size_t start = 0;
        while (start <= w.size())
        {
            const size_t end = w.find(L';', start);
            std::wstring item = w.substr(start, end == std::wstring::npos ? std::wstring::npos : end - start);
            while (!item.empty() && item.front() == L' ') item.erase(item.begin());
            while (!item.empty() && item.back() == L' ') item.pop_back();
            if (!item.empty())
                items.push_back(item);
            if (end == std::wstring::npos)
                break;
            start = end + 1;
        }
        return items;
    }

    // The teachers of the field, as model or model:weight separated by semicolons; false for a weight out of its form.
    bool typed_teachers(json& teachers)
    {
        teachers = json::array();
        for (const std::wstring& item : typed_list(field_text("teachers")))
        {
            json teacher = json::object();
            const size_t colon = item.rfind(L':');
            teacher["model"] = narrow(item.substr(0, colon));
            if (colon != std::wstring::npos)
            {
                const std::wstring w = item.substr(colon + 1);
                wchar_t* end = nullptr;
                const double weight = std::wcstod(w.c_str(), &end);
                if (w.empty() || !end || *end != L'\0' || !(weight > 0))
                    return false;
                teacher["weight"] = weight;
            }
            teachers.push_back(teacher);
        }
        return true;
    }

    // The tasks on passages typed in their field (D30), in lower case: known ones, each once, one at least, and a
    // translation alone with two languages typed at least.
    bool typed_tasks(json& tasks)
    {
        static const char* const known[] = {"summary", "explanation", "questions", "translation", "tool_calls"};
        tasks = json::array();
        std::vector<std::string> seen;
        for (std::wstring item : typed_list(field_text("tasks")))
        {
            for (wchar_t& c : item) c = static_cast<wchar_t>(std::towlower(c));
            const std::string task = narrow(item);
            bool ok = std::find(seen.begin(), seen.end(), task) == seen.end();
            bool listed = false;
            for (const char* k : known)
                listed = listed || task == k;
            if (!ok || !listed)
                return false;
            seen.push_back(task);
            tasks.push_back(task);
        }
        // A translation goes from one language of the page into another: alone, it needs two, an empty field
        // giving the two of the component.
        std::set<std::wstring> languages;
        for (std::wstring language : typed_list(field_text("languages")))
        {
            for (wchar_t& c : language) c = static_cast<wchar_t>(std::towlower(c));
            languages.insert(language);
        }
        if (tasks.size() == 1 && seen[0] == "translation" && languages.size() == 1)
            return false;
        return tasks.size() > 0;
    }

    // The tasks of a generation as the language of the window names them, separated by commas.
    std::wstring task_words(const json& tasks)
    {
        std::wstring w;
        for (const json& t : tasks.elements())
            w += (w.empty() ? L"" : L", ") + tr(("task_" + t.as_string()).c_str());
        return w;
    }

    // A choice typed in a field: its text without spaces around, in lower case.
    std::string typed_choice(const char* label)
    {
        std::wstring w = field_text(label);
        while (!w.empty() && w.front() == L' ') w.erase(w.begin());
        while (!w.empty() && w.back() == L' ') w.pop_back();
        for (wchar_t& c : w) c = static_cast<wchar_t>(std::towlower(c));
        return narrow(w);
    }

    /*
        The generative models of Albireo, which the service reads every five minutes: every one of them in the list
        of the teachers, which Albireo downloads when it does not hold it, and those it installed in the list of the
        models a session of adapters fine-tunes, "-" first for none. A list is written again only when the models
        change, and the choice made stays while its model does.
    */
    std::vector<std::string> teacher_ids;

    void fill_models(const json& models)
    {
        if (!models.is_array())
            return;
        std::vector<std::wstring> teachers, installed;
        std::vector<std::string> ids;
        installed.push_back(L"-");
        for (const json& m : models.elements())
        {
            const std::string id = m["id"].as_string();
            const bool held = m["installed"].as_bool(false);
            ids.push_back(id);
            teachers.push_back(widen(id) + L"   (" + tr(held ? "installed" : "to_download") +
                (m["served"].as_bool(false) ? L", " + tr("served") : std::wstring()) + L")");
            if (held)
                installed.push_back(widen(id));
        }
        for (field& f : fields)
        {
            const std::string label = f.label;
            if ((label != "teacher_pick" && label != "base_model") || !f.edit)
                continue;
            const std::vector<std::wstring>& lines = label == "teacher_pick" ? teachers : installed;
            std::wstring listed;
            for (const std::wstring& l : lines)
                listed += l + L"\n";
            if (listed == f.filled)
                continue;
            const std::wstring chosen = label == "base_model" ? field_text("base_model") : std::wstring();
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (const std::wstring& l : lines)
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(l.c_str()));
            if (label == "base_model")
            {
                // The model chosen stays chosen while it is listed, found by its whole identifier.
                const LRESULT at = SendMessageW(f.edit, CB_FINDSTRINGEXACT, static_cast<WPARAM>(-1),
                    reinterpret_cast<LPARAM>((chosen.empty() ? std::wstring(L"-") : chosen).c_str()));
                SendMessageW(f.edit, CB_SETCURSEL, static_cast<WPARAM>(at == CB_ERR ? 0 : at), 0);
            }
            f.filled = listed;
        }
        teacher_ids = ids;
    }

    // A teacher chosen in the list joins the teachers of the field, with a weight of one, once.
    void add_teacher(field& pick)
    {
        const LRESULT at = SendMessageW(pick.edit, CB_GETCURSEL, 0, 0);
        SendMessageW(pick.edit, CB_SETCURSEL, static_cast<WPARAM>(-1), 0);
        if (at < 0 || static_cast<size_t>(at) >= teacher_ids.size())
            return;
        const std::wstring id = widen(teacher_ids[static_cast<size_t>(at)]);
        std::wstring teachers = field_text("teachers");
        for (const std::wstring& item : typed_list(teachers))
            if (item.substr(0, item.rfind(L':')) == id)
                return;
        teachers += (typed_list(teachers).empty() ? std::wstring() : std::wstring(L"; ")) + id;
        for (field& f : fields)
            if (std::string(f.label) == "teachers" && f.edit)
            {
                SetWindowTextW(f.edit, teachers.c_str());
                SendMessageW(f.edit, EM_SETMODIFY, TRUE, 0);
            }
    }

    void on_action(const std::string& label)
    {
        json requests = json::array();
        json q = json::object();
        if (label == "save_policy")
        {
            // The lists separated by semicolons; yes or oui (ja, si) turns a choice on.
            const auto list = [](const std::wstring& w) {
                json a = json::array();
                size_t start = 0;
                while (start <= w.size())
                {
                    const size_t end = w.find(L';', start);
                    std::wstring item = w.substr(start, end == std::wstring::npos ? std::wstring::npos : end - start);
                    while (!item.empty() && item.front() == L' ') item.erase(item.begin());
                    while (!item.empty() && item.back() == L' ') item.pop_back();
                    if (!item.empty())
                        a.push_back(narrow(item));
                    if (end == std::wstring::npos)
                        break;
                    start = end + 1;
                }
                return a;
            };
            // yes, oui, ja, si (and true, 1) or no, non, nein (and false, 0), in any case: anything else is refused,
            // so that a choice mistyped never turns the fictive values off.
            const auto answer = [](std::wstring w, int& value) {
                while (!w.empty() && w.front() == L' ') w.erase(w.begin());
                while (!w.empty() && w.back() == L' ') w.pop_back();
                for (wchar_t& c : w) c = static_cast<wchar_t>(std::towlower(c));
                if (w == L"yes" || w == L"oui" || w == L"ja" || w == L"si" || w == L"s\u00ec" || w == L"s\u00ed" ||
                        w == L"true" || w == L"1")
                    value = 1;
                else if (w == L"no" || w == L"non" || w == L"nein" || w == L"false" || w == L"0")
                    value = 0;
                else
                    return false;
                return true;
            };
            int pseudonymize = 1, import_pseudonymize = 1;
            if (!answer(field_text("pseudonymize"), pseudonymize) ||
                    !answer(field_text("import_pseudonymize"), import_pseudonymize))
            {
                MessageBoxW(window, tr("yes_no").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            // A quota of the day that does not read as a number would remove the bound: it is asked again.
            const long long daily = field_number("daily_transfer_mb", -1);
            if (daily < 0 || daily > (1LL << 24) || (daily > 0 && daily < 64))
            {
                MessageBoxW(window, tr("daily_quota_form").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            // The fields the window shows, the folders only when it read them: the elevated copy keeps every other
            // choice of the current policy.
            json p = json::object();
            if (folders_known)
            {
                p["included_folders"] = list(field_text("included_folders"));
                p["excluded_folders"] = list(field_text("excluded_folders"));
                p["import_folder"] = narrow(field_text("import_folder"));
            }
            p["max_file_mb"] = std::max<long long>(1, std::min<long long>(4096, field_number("max_file_mb", 64)));
            p["pseudonymize"] = pseudonymize == 1;
            p["import_pseudonymize"] = import_pseudonymize == 1;
            int local_documents = 1;
            if (!answer(field_text("local_documents"), local_documents))
            {
                MessageBoxW(window, tr("yes_no").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            p["local_documents"] = local_documents == 1;
            int teacher_generation = 1;
            if (!answer(field_text("teacher_generation"), teacher_generation))
            {
                MessageBoxW(window, tr("yes_no").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            p["teacher_generation"] = teacher_generation == 1;
            p["refused_licenses"] = list(field_text("refused_licenses"));
            int teacher_documents = 1;
            if (!answer(field_text("teacher_documents"), teacher_documents))
            {
                MessageBoxW(window, tr("yes_no").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            p["teacher_documents"] = teacher_documents == 1;
            // What a subscription exchanges with the relay in a day at most, in megabytes, 0 for no bound (D31).
            p["daily_transfer_mb"] = daily;
            // A level chosen anew sets its floor and its bound; the elevated copy keeps those of the policy otherwise.
            for (const field& f : fields)
                if (std::string(f.label) == "protection" && f.edit)
                {
                    const LRESULT level = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
                    if (level >= 0 && level < protection_level_count && level != protection_read)
                    {
                        p["noise_floor"] = protection_levels[level].noise_floor;
                        p["max_epsilon"] = protection_levels[level].max_epsilon;
                    }
                }
            q["type"] = "policy";
            q["fields"] = p;
            q["read"] = policy_read;
            requests.push_back(q);
        }
        else if (label == "create" || label == "new_version")
        {
            /*
                A new schema of the pool opens from the entry "new schema" with its name, the first session of the
                pool opening its default schema; the next version of the schema chosen takes the rules of the page
                and starts from the state of that schema (D23, D24).
            */
            const std::string chosen = selected_schema();
            const bool pooled = last_status["roles"]["schemas"].size() > 0;
            const std::string schema_name = narrow(field_text("schema_name"));
            if (label == "new_version" && chosen.empty())
            {
                MessageBoxW(window, tr("schema_pick").c_str(), L"Albireo-Training", MB_ICONINFORMATION);
                return;
            }
            if (label == "create" && pooled && (!chosen.empty() || schema_name.empty()))
            {
                MessageBoxW(window, tr("schema_pick_new").c_str(), L"Albireo-Training", MB_ICONINFORMATION);
                return;
            }
            json m = json::object();
            if (label == "create" && !schema_name.empty())
                m["schema"] = schema_name;
            const std::string title = narrow(field_text("title"));
            const std::string architecture = typed_choice("architecture"), objective = typed_choice("objective"),
                folder = narrow(field_text("data_folder"));
            if (objective != "foundation" && objective != "distillation" && objective != "fine_tuning" &&
                    objective != "adapters")
            {
                MessageBoxW(window, tr("bad_choice").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            m["title"] = title.empty() ? std::string("Albireo-Training") : title;
            m["architecture"] = architecture.empty() ? std::string("cygnus-s") : architecture;
            // Adapters fine-tune the model of Albireo chosen in its list, at the rank given.
            if (objective == "adapters")
            {
                const std::string model = narrow(field_text("base_model"));
                if (model.empty() || model == "-")
                {
                    MessageBoxW(window, tr("pick_base_model").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return;
                }
                json adapters = json::object();
                adapters["rank"] = std::max<long long>(1, std::min<long long>(256, field_number("adapter_rank", 16)));
                adapters["alternate"] = field_text("adapter_exact") != L"no";
                m["base_model"] = model;
                m["adapters"] = adapters;
            }
            m["objective"] = objective == "adapters" ? std::string("fine_tuning") : objective;
            if (!folder.empty())
                m["data_folder"] = folder;
            const std::string taken_up = narrow(field_text("start_from"));
            if (!taken_up.empty())
                m["start_from"] = taken_up;
            m["rounds"] = std::max<long long>(1, field_number("rounds", 40));
            m["round_seconds"] = std::max<long long>(60, 60 * field_number("round_minutes", 60));
            m["min_students"] = std::max<long long>(1, field_number("min_students", 2));
            m["secure_aggregation"] = field_text("secure_aggregation") == L"yes";
            // The contribution under which a student leaves the session, given in percent (D31).
            m["min_contribution"] = static_cast<double>(std::max<long long>(0, std::min<long long>(90,
                field_number("min_contribution", 0)))) / 100.0;
            m["inner_steps"] = 20;
            /*
                A distillation whose students write their dialogues with the teachers of the page, each student
                writing as many with each teacher it receives, in the languages of the page; a fine tuning, of
                adapters or of an export, whose students write their examples so (D30). On their documents as well,
                the students write on passages the tasks of the page.
            */
            const bool students_write = field_text("students_write") == L"yes";
            if (field_text("students_documents") == L"yes" && (!students_write || objective == "foundation"))
            {
                MessageBoxW(window, tr("documents_need_students").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            if (objective != "foundation" && students_write)
            {
                json teachers, tasks;
                const std::string rule = typed_choice("teacher_rule");
                const bool documents = field_text("students_documents") == L"yes";
                if (!typed_teachers(teachers) || (rule != "draw" && rule != "assigned"))
                {
                    MessageBoxW(window, tr("bad_choice").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return;
                }
                if (documents && !typed_tasks(tasks))
                {
                    MessageBoxW(window, tr("bad_tasks").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return;
                }
                if (teachers.size() == 0)
                {
                    MessageBoxW(window, tr("no_teacher").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return;
                }
                json generation = json::object(), languages = json::array();
                generation["dialogues"] = std::max<long long>(10, std::min<long long>(100000,
                    field_number("dialogues", 500)));
                for (std::wstring language : typed_list(field_text("languages")))
                {
                    for (wchar_t& c : language) c = static_cast<wchar_t>(std::towlower(c));
                    languages.push_back(narrow(language));
                }
                if (languages.size() > 0)
                    generation["languages"] = languages;
                // The answers and the passages after the window of the architecture, or after the 1024 tokens of an
                // example of adapters, a passage, its task and an answer fitting in it.
                const bool adapted = objective == "adapters";
                generation["max_answer_tokens"] = adapted ? 256 : architecture == "cygnus-m" ? 640 :
                    architecture == "cygnus-test" ? 64 : 192;
                if (documents)
                {
                    generation["documents"] = true;
                    generation["tasks"] = tasks;
                    generation["passage_chars"] = adapted ? 600 : architecture == "cygnus-m" ? 1500 :
                        architecture == "cygnus-test" ? 200 : 500;
                }
                m["teachers"] = teachers;
                m["teacher_rule"] = rule;
                m["generation"] = generation;
            }
            q["type"] = label == "create" ? "master_create" : "master_version";
            if (label == "new_version")
            {
                // A version goes on from the state of its schema, and takes up no export.
                m.erase("start_from");
                q["session"] = chosen;
            }
            q["master"] = m;
            requests.push_back(q);
        }
        else if (label == "accept")
        {
            // The requests the schema shown keeps for a decision, 64 at a time, which one confirmation takes.
            const json& roles = last_status["roles"];
            if (roles.is_object())
                for (const json& p : shown_master(roles)["pending"].elements())
                {
                    if (requests.size() == 64)
                    {
                        MessageBoxW(window, tr("assign_first").c_str(), L"Albireo-Training", MB_ICONINFORMATION);
                        break;
                    }
                    json a = json::object();
                    a["type"] = "master_accept";
                    a["key"] = p["key"].as_string();
                    requests.push_back(a);
                }
        }
        else if (label == "assign" || label == "exclude" || label == "readmit")
        {
            // The computer chosen in the list, when the action applies to where it stands: a schema chosen takes any
            // computer of the pool that is not excluded, moved there at once.
            const pool_choice* c = chosen_student();
            const std::string chosen = selected_schema();
            const bool waiting = c && (c->state == "waiting" || c->state == "returning");
            const bool assignable = c && !c->identity.empty() && c->state != "excluded";
            const bool fits = c && (label == "assign" ? (chosen.empty() ? waiting : assignable) :
                label == "readmit" ? c->state == "excluded" : (c->state != "excluded" && c->state != "leaving"));
            if (!fits)
            {
                MessageBoxW(window, tr("pick_student").c_str(), L"Albireo-Training", MB_ICONINFORMATION);
                return;
            }
            if (label == "readmit")
            {
                q["type"] = "master_readmit";
                q["identity"] = c->identity;
            }
            else if (label == "assign" && !chosen.empty())
            {
                q["type"] = "master_assign";
                q["identity"] = c->identity;
                q["session"] = chosen;
            }
            else
            {
                q["type"] = label == "assign" ? "master_accept" : "master_exclude";
                q["key"] = c->key;
            }
            requests.push_back(q);
        }
        else if (label == "assign_teacher")
        {
            // The member chosen in the list, of the schema shown, and the teacher chosen among those of that schema.
            const pool_choice* c = chosen_student();
            const long long rank = chosen_teacher();
            if (!c || c->key.empty() || (c->state != "assigned" && c->state != "joining"))
            {
                MessageBoxW(window, tr("pick_student").c_str(), L"Albireo-Training", MB_ICONINFORMATION);
                return;
            }
            if (rank < -1)
            {
                MessageBoxW(window, tr("pick_teacher").c_str(), L"Albireo-Training", MB_ICONINFORMATION);
                return;
            }
            q["type"] = "master_teacher";
            q["key"] = c->key;
            q["rank"] = rank;
            requests.push_back(q);
        }
        else if (label == "pause" || label == "resume")
        {
            q["type"] = label == "pause" ? "master_pause" : "master_resume";
            if (!selected_schema().empty())
                q["session"] = selected_schema();
            requests.push_back(q);
        }
        else if (label == "destroy_schema")
        {
            if (selected_schema().empty())
            {
                MessageBoxW(window, tr("schema_pick").c_str(), L"Albireo-Training", MB_ICONINFORMATION);
                return;
            }
            q["type"] = "master_destroy";
            q["session"] = selected_schema();
            requests.push_back(q);
        }
        else if (label == "save_computer")
        {
            const std::string name = narrow(field_text("computer_name"));
            bool clean = name.size() <= 64;
            for (const char ch : name)
                clean = clean && static_cast<unsigned char>(ch) >= 0x20 && ch != 0x7f;
            if (!clean)
            {
                MessageBoxW(window, tr("name_form").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            q["type"] = "student_computer";
            q["name"] = name;
            q["available"] = field_text("available") != L"no";
            requests.push_back(q);
        }
        else if (label == "generate")
        {
            // The teachers as model or model:weight, separated by semicolons; the length of the answers and of the
            // passages after the window of the architecture.
            json teachers;
            if (!typed_teachers(teachers))
            {
                MessageBoxW(window, tr("bad_choice").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            const std::string architecture = typed_choice("architecture");
            if (teachers.size() == 0)
            {
                MessageBoxW(window, tr("no_teacher").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            json settings = json::object(), languages = json::array();
            settings["dialogues"] = std::max<long long>(1, std::min<long long>(200000, field_number("dialogues", 500)));
            for (std::wstring language : typed_list(field_text("languages")))
            {
                for (wchar_t& c : language) c = static_cast<wchar_t>(std::towlower(c));
                languages.push_back(narrow(language));
            }
            if (languages.size() > 0)
                settings["languages"] = languages;
            settings["max_answer_tokens"] = architecture == "cygnus-m" ? 640 : architecture == "cygnus-test" ? 64 : 192;
            settings["passage_chars"] = architecture == "cygnus-m" ? 1500 : architecture == "cygnus-test" ? 200 : 500;
            // The tasks on the passages of the folder of the data (D30), those of the component when none is typed.
            if (!typed_list(field_text("tasks")).empty())
            {
                json tasks;
                if (!typed_tasks(tasks))
                {
                    MessageBoxW(window, tr("bad_tasks").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return;
                }
                settings["tasks"] = tasks;
            }
            q["type"] = "distillation_start";
            q["settings"] = settings;
            q["teachers"] = teachers;
            const std::string folder = narrow(field_text("data_folder"));
            if (!folder.empty())
                q["data_folder"] = folder;
            requests.push_back(q);
        }
        else if (label == "stop_generation") { q["type"] = "distillation_stop"; requests.push_back(q); }
        else if (label == "clear_generation") { q["type"] = "distillation_clear"; requests.push_back(q); }
        else if (label == "show_key") { q["type"] = "master_key"; requests.push_back(q); }
        else if (label == "dissolve" || label == "purge")
        {
            q["type"] = label == "dissolve" ? "master_dissolve" : "master_purge";
            if (!selected_schema().empty())
                q["session"] = selected_schema();
            requests.push_back(q);
        }
        else if (label == "export")
        {
            BROWSEINFOW bi = {};
            bi.hwndOwner = window;
            bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
            PIDLIST_ABSOLUTE list = SHBrowseForFolderW(&bi);
            wchar_t path[MAX_PATH] = {};
            if (!list || !SHGetPathFromIDListW(list, path))
                return;
            CoTaskMemFree(list);
            q["type"] = "master_export";
            q["folder"] = narrow(path);
            if (!selected_schema().empty())
                q["session"] = selected_schema();
            requests.push_back(q);
        }
        else if (label == "join")
        {
            json st = json::object();
            q["type"] = "student_join";
            q["student"] = st;
            requests.push_back(q);
        }
        else if (label == "leave") { q["type"] = "student_leave"; requests.push_back(q); }
        else if (label == "inventory") { q["type"] = "inventory"; requests.push_back(q); }
        else if (label == "save")
        {
            json r = json::object();
            r["url"] = narrow(field_text("relay_url"));
            r["grant"] = narrow(field_text("grant"));
            q["type"] = "relay";
            q["settings"] = r;
            requests.push_back(q);
        }
        else if (label == "lead")
        {
            /*
                This computer becomes the master of its infrastructure: the identity it draws here is the
                one its students pin, and its private half never leaves this computer. It is drawn once,
                and a computer that follows a master draws none.
            */
            if (MessageBoxW(window, tr("lead_warning").c_str(), L"Albireo-Training",
                    MB_ICONQUESTION | MB_OKCANCEL) != IDOK)
                return;
            q["type"] = "master_become";
            requests.push_back(q);
        }
        else if (label == "follow")
        {
            const std::wstring named = field_text("master_fingerprint");
            if (named.size() != 64)
            {
                MessageBoxW(window, tr("fingerprint_form").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            q["type"] = "master_pin";
            q["fingerprint"] = narrow(named);
            requests.push_back(q);
        }
        if (requests.size() > 0)
            elevated(requests);
    }

    // The fields and the buttons of each tab under its text, in as many rows as the width needs: the text leaves the
    // room the shown tab takes.
    // ------------------------------------------------------------------------------------------
    // The look of the window: a rail of pages on the left, cards on the right, painted by the window.

    int sc(HWND h, int size96) { return ui::px(h, size96); }
    int rail_width(HWND h) { return sc(h, 220); }

    RECT rail_item(HWND h, int i)
    {
        const int rank = rank_of_tab(i);
        const int top = sc(h, 78) + (rank < 0 ? 0 : rank) * sc(h, 34);
        RECT r = {sc(h, 10), top, rail_width(h) - sc(h, 10), top + sc(h, 30)};
        return r;
    }

    // The page without its margins: everything of a page is placed and painted inside it.
    RECT content_rect(HWND h)
    {
        RECT c = {};
        GetClientRect(h, &c);
        RECT r = {rail_width(h) + sc(h, 22), sc(h, 18), c.right - sc(h, 22), c.bottom - sc(h, 16)};
        return r;
    }

    void card(HDC dc, const RECT& r, COLORREF fill, COLORREF edge, int radius96 = 10)
    {
        const HPEN pen = CreatePen(PS_SOLID, 1, edge);
        const HBRUSH brush = CreateSolidBrush(fill);
        const HGDIOBJ op = SelectObject(dc, pen), ob = SelectObject(dc, brush);
        const int radius = sc(window, radius96);
        RoundRect(dc, r.left, r.top, r.right, r.bottom, radius, radius);
        SelectObject(dc, op);
        SelectObject(dc, ob);
        DeleteObject(pen);
        DeleteObject(brush);
    }

    void write(HDC dc, const std::wstring& t, RECT r, COLORREF color, ui::font_kind kind, UINT flags = DT_LEFT)
    {
        const HGDIOBJ of = SelectObject(dc, ui::font(window, kind));
        SetTextColor(dc, color);
        SetBkMode(dc, TRANSPARENT);
        DrawTextW(dc, t.c_str(), static_cast<int>(t.size()), &r, flags | DT_NOPREFIX | DT_END_ELLIPSIS);
        SelectObject(dc, of);
    }

    void dot(HDC dc, int x, int y, int radius, COLORREF color)
    {
        const HBRUSH brush = CreateSolidBrush(color);
        const HGDIOBJ ob = SelectObject(dc, brush);
        const HGDIOBJ op = SelectObject(dc, GetStockObject(NULL_PEN));
        Ellipse(dc, x - radius, y - radius, x + radius + 1, y + radius + 1);
        SelectObject(dc, ob);
        SelectObject(dc, op);
        DeleteObject(brush);
    }

    // A value of the status, or a dash where the service says nothing of it.
    std::wstring value_of(const json& o, const char* name)
    {
        if (!o.is_object() || !o.contains(name)) return L"\u2014";
        const json& v = o[name];
        if (v.is_string()) return widen(v.as_string());
        return widen(v.dump());
    }

    void paint_rail(HDC dc, HWND h)
    {
        RECT c = {};
        GetClientRect(h, &c);
        RECT r = {0, 0, rail_width(h), c.bottom};
        const HBRUSH brush = CreateSolidBrush(color_rail);
        FillRect(dc, &r, brush);
        DeleteObject(brush);
        const HPEN pen = CreatePen(PS_SOLID, 1, RGB(226, 229, 236));
        const HGDIOBJ op = SelectObject(dc, pen);
        MoveToEx(dc, r.right - 1, 0, nullptr);
        LineTo(dc, r.right - 1, c.bottom);
        SelectObject(dc, op);
        DeleteObject(pen);

        const int icon = sc(h, 30);
        const HICON mark = static_cast<HICON>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDI_APP),
            IMAGE_ICON, icon, icon, LR_DEFAULTCOLOR));
        if (mark)
        {
            DrawIconEx(dc, sc(h, 16), sc(h, 18), mark, icon, icon, 0, nullptr, DI_NORMAL);
            DestroyIcon(mark);
        }
        RECT t = {sc(h, 56), sc(h, 18), rail_width(h) - sc(h, 8), sc(h, 36)};
        write(dc, L"Albireo-Training", t, color_ink, ui::font_kind::bold);
        RECT v = {sc(h, 56), sc(h, 36), rail_width(h) - sc(h, 8), sc(h, 52)};
        write(dc, widen(ALBIREO_TRAINING_VERSION), v, color_dim, ui::font_kind::note);

        static const char* names[] = {"tab_state", "tab_workspace", "tab_resources", "tab_data", "tab_master",
                                      "tab_student", "tab_observation", "tab_settings"};
        for (int i : shown_tabs())
        {
            const RECT item = rail_item(h, i);
            if (i == current_page)
                card(dc, item, color_card, RGB(224, 227, 234), 7);
            else if (i == hovered_page)
                card(dc, item, RGB(232, 235, 240), RGB(232, 235, 240), 7);
            RECT label = {item.left + sc(h, 12), item.top, item.right - sc(h, 8), item.bottom};
            write(dc, tr(names[i]), label, i == current_page ? color_ink : RGB(43, 50, 66),
                i == current_page ? ui::font_kind::bold : ui::font_kind::normal, DT_VCENTER | DT_SINGLELINE);
        }
    }

    // The title of the page and the line that says what it is for.
    int paint_header(HDC dc, HWND h, const RECT& c)
    {
        static const char* titles[] = {"tab_state", "tab_workspace", "tab_resources", "tab_data", "tab_master",
                                       "tab_student", "tab_observation", "tab_settings"};
        static const char* notes[] = {"note_state", "note_workspace", "note_resources", "note_data", "note_master",
                                      "note_student", "note_observation", "note_settings"};
        RECT t = {c.left, c.top, c.right, c.top + sc(h, 30)};
        write(dc, tr(titles[current_page]), t, color_ink, ui::font_kind::title);
        RECT n = {c.left, c.top + sc(h, 30), c.right, c.top + sc(h, 50)};
        write(dc, tr(notes[current_page]), n, color_dim, ui::font_kind::note);
        return c.top + sc(h, 62);
    }

    // One line of a card: its name on the left, its value on the right.
    void card_line(HDC dc, HWND h, const RECT& box, int row, const std::wstring& name, const std::wstring& value)
    {
        const int top = box.top + sc(h, 44) + row * sc(h, 22);
        RECT k = {box.left + sc(h, 14), top, box.left + (box.right - box.left) / 2, top + sc(h, 20)};
        RECT v = {k.right, top, box.right - sc(h, 14), top + sc(h, 20)};
        write(dc, name, k, color_dim, ui::font_kind::note, DT_SINGLELINE | DT_VCENTER);
        write(dc, value, v, color_ink, ui::font_kind::normal, DT_SINGLELINE | DT_VCENTER | DT_RIGHT);
    }

    void paint_role_card(HDC dc, HWND h, const RECT& box, bool master, const json& s)
    {
        card(dc, box, color_card, color_edge);
        dot(dc, box.left + sc(h, 20), box.top + sc(h, 22), sc(h, 5), master ? color_master : color_student);
        RECT t = {box.left + sc(h, 32), box.top + sc(h, 12), box.right - sc(h, 14), box.top + sc(h, 34)};
        write(dc, tr(master ? "role_master" : "role_student"), t, color_ink, ui::font_kind::subtitle);
        const json& roles = s["roles"];
        const json& role = roles.is_object() ? (master ? roles["master"] : roles["student"]) : json();
        if (!role.is_object())
        {
            RECT e = {box.left + sc(h, 14), box.top + sc(h, 46), box.right - sc(h, 14), box.bottom - sc(h, 12)};
            write(dc, tr(master ? "no_master" : "no_student"), e, color_dim, ui::font_kind::normal, DT_WORDBREAK);
            return;
        }
        if (master)
        {
            card_line(dc, h, box, 0, tr("field_session"), value_of(role, "title"));
            card_line(dc, h, box, 1, tr("field_identity"),
                widen(last_status["roles"]["role"]["fingerprint"].as_string().substr(0, 16)));
            card_line(dc, h, box, 2, tr("field_objective"), value_of(role, "objective"));
            card_line(dc, h, box, 3, tr("field_iteration"), value_of(role, "rounds") + L" / " +
                value_of(role, "rounds_planned"));
            card_line(dc, h, box, 4, tr("field_students"), value_of(role, "members"));
            card_line(dc, h, box, 5, tr("field_architecture"), value_of(role, "architecture"));
        }
        else
        {
            card_line(dc, h, box, 0, tr("field_session"), value_of(role, "session"));
            card_line(dc, h, box, 1, tr("field_iteration"), value_of(role, "round"));
            card_line(dc, h, box, 2, tr("field_documents"), value_of(role, "documents"));
            card_line(dc, h, box, 3, tr("field_share"), value_of(role, "data_bytes"));
            card_line(dc, h, box, 4, tr("field_frozen"), value_of(role, "frozen_policy"));
            card_line(dc, h, box, 5, tr("field_last_error"), value_of(role, "last_error"));
        }
    }

    int state_footer(HWND h, const RECT& c);

    void paint_state_page(HDC dc, HWND h, const RECT& c, int top)
    {
        const int footer = state_footer(h, c);
        const RECT line = {c.left, c.bottom - footer, c.right, c.bottom - footer + 1};
        HBRUSH bar = CreateSolidBrush(RGB(228, 231, 238));
        FillRect(dc, &line, bar);
        DeleteObject(bar);
        const json& s = last_status;
        if (!s.is_object() || !s.contains("compute"))
        {
            RECT box = {c.left, top, c.right, top + sc(h, 70)};
            card(dc, box, color_card, color_edge);
            RECT t = {box.left + sc(h, 14), box.top + sc(h, 14), box.right - sc(h, 14), box.bottom};
            write(dc, tr("no_service"), t, color_dim, ui::font_kind::normal, DT_WORDBREAK);
            return;
        }
        const int gap = sc(h, 14), half = (c.right - c.left - gap) / 2, tall = sc(h, 196);
        RECT left = {c.left, top, c.left + half, top + tall};
        RECT right = {c.left + half + gap, top, c.right, top + tall};
        paint_role_card(dc, h, left, true, s);
        paint_role_card(dc, h, right, false, s);

        const int row = top + tall + gap, band = sc(h, 92), third = (c.right - c.left - 2 * gap) / 3;
        const json& r = s["readings"];
        for (int i = 0; i < 3; ++i)
        {
            RECT box = {c.left + i * (third + gap), row, c.left + i * (third + gap) + third, row + band};
            card(dc, box, color_card, color_edge);
            RECT k = {box.left + sc(h, 14), box.top + sc(h, 12), box.right - sc(h, 14), box.top + sc(h, 28)};
            RECT v = {box.left + sc(h, 14), box.top + sc(h, 30), box.right - sc(h, 14), box.top + sc(h, 58)};
            RECT n = {box.left + sc(h, 14), box.top + sc(h, 60), box.right - sc(h, 14), box.bottom - sc(h, 8)};
            if (i == 0)
            {
                write(dc, tr("tab_workspace"), k, color_dim, ui::font_kind::note);
                write(dc, widen(ui::format_size(static_cast<unsigned long long>(
                    std::max(0.0, s["budget"].as_double())))), v, color_ink, ui::font_kind::subtitle);
                write(dc, tr("reserve") + L" " + widen(ui::format_size(static_cast<unsigned long long>(
                    std::max(0.0, s["reserve"].as_double())))), n, color_dim, ui::font_kind::note);
            }
            else if (i == 1)
            {
                write(dc, tr("compute_state"), k, color_dim, ui::font_kind::note);
                const bool on = s["compute"].as_bool();
                write(dc, on ? tr("computing") : (s["enabled"].as_bool() ? tr("paused") : tr("disabled")), v,
                    on ? color_good : color_ink, ui::font_kind::subtitle);
                std::wstring why;
                const json& reasons = s["reasons"];
                for (const json& x : reasons.elements())
                    why += (why.empty() ? L"" : L", ") + tr(x.as_string());
                write(dc, why.empty() ? tr("cap") + L" " + std::to_wstring(s["cpu_cap"].as_int()) + L" %" : why, n,
                    color_dim, ui::font_kind::note);
            }
            else
            {
                write(dc, tr("readings"), k, color_dim, ui::font_kind::note);
                write(dc, number(r["cpu_celsius"].as_double(-1), "C"), v, color_ink, ui::font_kind::subtitle);
                write(dc, L"GPU " + number(r["gpu_celsius"].as_double(-1), "C") + L"   " + tr("memory") + L" " +
                    number(r["memory_available"].as_double(-1) * 100, "%"), n, color_dim, ui::font_kind::note);
            }
        }
    }

    // The height a row takes: a folder carries its field under its name, the others beside it.
    int row_height(HWND h, const field& f)
    {
        return sc(h, f.kind == row_kind::folder || f.kind == row_kind::file ? 76 : 52);
    }

    /*
        The height the status of a page takes above its cards: what the service says of the roles on the
        pages that lead them, of the policy and of the relay on the others.  A page without rows gives it
        everything it has.
    */
    // How far the cards of the page are scrolled, and what they take in all; a page change starts over.
    int scroll = 0, page_height = 0;

    /*
        What a page gives to each of its parts: the status of the service on its card, the cards of the
        settings between it and the bar of the actions, and that bar.  A window too short for all three
        takes from the status first, and leaves the cards nothing rather than a band turned inside out.
    */
    struct page_space
    {
        int status = 0;         // the height of the card of the status
        int footer = 0;         // the height of the bar of the actions
        int cards_top = 0;      // the band the cards of the settings are drawn and placed in
        int cards_bottom = 0;
    };

    int footer_height(HWND h, const RECT& c);

    page_space space_of_page(HWND h, const RECT& c, int top, bool has_rows)
    {
        page_space p;
        p.footer = footer_height(h, c);
        const int whole = std::max(0, static_cast<int>(c.bottom - top) - p.footer);
        const bool roles = current_page == tab_master || current_page == tab_student;
        // The status takes a share of the page, between a floor and a ceiling: the roles say the most.
        const int wanted = std::max<int>(sc(h, roles ? 150 : 96),
            std::min<int>(sc(h, roles ? 300 : 190), whole * (roles ? 38 : 28) / 100));
        if (!has_rows)
        {
            p.status = whole;
            p.cards_top = p.cards_bottom = c.bottom - p.footer;
            return p;
        }
        // The cards keep room for one of them at least; what is left over goes to the status.
        p.status = std::max(sc(h, 60), std::min(wanted, whole - sc(h, 120)));
        p.cards_top = top + p.status + sc(h, 16);
        p.cards_bottom = c.bottom - p.footer;
        if (p.cards_bottom - p.cards_top < sc(h, 60))
        {
            // A window too short for both: the status keeps what the cards cannot use.
            p.cards_top = p.cards_bottom = c.bottom - p.footer;
            p.status = whole;
        }
        return p;
    }

    /*
        The actions of the page in their bar: each takes the width of its text, and the bar wraps onto
        another row when the next one would leave the page.  The places are given from the top of the bar.
    */
    std::vector<RECT> wrapped_places(HWND h, const RECT& c, const std::vector<HWND>& buttons, int& rows);

    std::vector<RECT> action_places(HWND h, const RECT& c, int& rows)
    {
        std::vector<HWND> buttons;
        for (const action& a : actions)
            if (a.tab == current_page) buttons.push_back(a.button);
        return wrapped_places(h, c, buttons, rows);
    }


    // The card a group of rows makes: its heading, its rows and the place it takes.
    struct group_box
    {
        const char* heading;
        std::vector<size_t> rows;   // the rows of the page, by their rank among the fields
        RECT box;                   // the card itself, under its heading
    };

    /*
        The cards of a page: the rows of the page gathered by their heading, in the order they are
        declared, laid out in one or two columns according to the width, the shorter column taking the
        next card.  The place of each row is kept in the field it belongs to.
    */
    std::vector<group_box> page_groups(HWND h, const RECT& c, const page_space& room)
    {
        std::vector<group_box> groups;
        for (size_t i = 0; i < fields.size(); ++i)
        {
            if (fields[i].tab != current_page) continue;
            if (groups.empty() || std::string(groups.back().heading) != fields[i].group)
            {
                group_box g;
                g.heading = fields[i].group;
                g.box = RECT{0, 0, 0, 0};
                groups.push_back(g);
            }
            groups.back().rows.push_back(i);
        }
        if (groups.empty())
        {
            // A page without rows scrolls nothing: the wheel is left to what it holds.
            page_height = 0;
            return groups;
        }
        const int pad = sc(h, 14), head = sc(h, 26);
        const int inner = c.right - c.left;
        const int columns = inner >= sc(h, 620) ? 2 : 1;
        const int width = (inner - (columns - 1) * pad) / columns;
        std::vector<int> height(static_cast<size_t>(columns), room.cards_top);
        const int started = room.cards_top;
        for (group_box& g : groups)
        {
            size_t column = 0;
            for (size_t k = 1; k < height.size(); ++k)
                if (height[k] < height[column]) column = k;
            int rows_height = sc(h, 10);
            for (size_t i : g.rows) rows_height += row_height(h, fields[i]);
            const int left = c.left + static_cast<int>(column) * (width + pad);
            g.box = RECT{left, height[column] + head, left + width, height[column] + head + rows_height};
            int y = g.box.top + sc(h, 5);
            for (size_t i : g.rows)
            {
                fields[i].box = RECT{g.box.left, y, g.box.right, y + row_height(h, fields[i])};
                y = fields[i].box.bottom;
            }
            height[column] = g.box.bottom + sc(h, 16);
        }
        int lowest = started;
        for (size_t k = 0; k < height.size(); ++k) lowest = std::max(lowest, height[k]);
        page_height = lowest - started;
        // What the window shows of the cards, once the page is scrolled.
        for (group_box& g : groups)
        {
            g.box.top -= scroll;
            g.box.bottom -= scroll;
            for (size_t i : g.rows)
            {
                fields[i].box.top -= scroll;
                fields[i].box.bottom -= scroll;
            }
        }
        return groups;
    }

    // The places of a bar of buttons, wrapped onto as many rows as the width of the page needs.
    std::vector<RECT> wrapped_places(HWND h, const RECT& c, const std::vector<HWND>& buttons, int& rows)
    {
        std::vector<RECT> places;
        const int height = sc(h, 32), gap = sc(h, 8);
        int x = c.left, y = 0;
        rows = 0;
        for (HWND b : buttons)
        {
            const int width = ui::button_width(b, sc(h, 104));
            if (rows == 0) rows = 1;
            else if (x + width > c.right)
            {
                x = c.left;
                y += height + gap;
                ++rows;
            }
            places.push_back(RECT{x, y, x + width, y + height});
            x += width + gap;
        }
        return places;
    }

    int bar_height(HWND h, int rows)
    {
        return rows == 0 ? 0 : rows * sc(h, 32) + (rows - 1) * sc(h, 8) + sc(h, 26);
    }

    int footer_height(HWND h, const RECT& c)
    {
        int rows = 0;
        action_places(h, c, rows);
        return bar_height(h, rows);
    }

    std::vector<RECT> state_places(HWND h, const RECT& c, int& rows)
    {
        return wrapped_places(h, c, {enable_button, disable_button, selftest_button}, rows);
    }

    int state_footer(HWND h, const RECT& c)
    {
        int rows = 0;
        state_places(h, c, rows);
        return bar_height(h, rows);
    }

    // A switch: the navy of the component when it is on, grey when it is off, with its knob.
    void paint_switch(HDC dc, HWND h, const RECT& where, bool on)
    {
        const int width = sc(h, 38), height = sc(h, 21);
        const RECT box = {where.right - width, (where.top + where.bottom) / 2 - height / 2, where.right,
            (where.top + where.bottom) / 2 + height - height / 2};
        card(dc, box, on ? RGB(22, 36, 79) : RGB(201, 206, 219), on ? RGB(22, 36, 79) : RGB(201, 206, 219),
            12);
        const int knob = sc(h, 16), margin = sc(h, 3);
        const int left = on ? box.right - knob - margin : box.left + margin;
        const RECT round = {left, box.top + margin, left + knob, box.top + margin + knob};
        card(dc, round, RGB(255, 255, 255), RGB(255, 255, 255), 10);
    }

    // The cards of a page of rows, each row with its name, the line that explains it and its value.
    void paint_form_page(HDC dc, HWND h, const RECT& c, int top)
    {
        int rows_here = 0;
        for (const field& f : fields)
            if (f.tab == current_page) ++rows_here;
        const page_space room = space_of_page(h, c, top, rows_here > 0);
        const std::vector<group_box> groups = page_groups(h, c, room);
        RECT status = {c.left, top, c.right, top + room.status};
        card(dc, status, color_card, color_edge);
        if (groups.empty() || room.cards_bottom - room.cards_top <= 0)
        {
            if (room.footer == 0) return;
            const RECT only = {c.left, c.bottom - room.footer, c.right, c.bottom - room.footer + 1};
            HBRUSH line = CreateSolidBrush(RGB(228, 231, 238));
            FillRect(dc, &only, line);
            DeleteObject(line);
            return;
        }
        // Nothing of the cards is drawn over the status of the page or over the bar of its actions.
        const int saved = SaveDC(dc);
        IntersectClipRect(dc, c.left, room.cards_top, c.right, room.cards_bottom);
        for (const group_box& g : groups)
        {
            RECT heading = {g.box.left + sc(h, 2), g.box.top - sc(h, 22), g.box.right, g.box.top - sc(h, 2)};
            write(dc, tr(g.heading), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE | DT_BOTTOM);
            card(dc, g.box, color_card, color_edge);
            bool first = true;
            for (size_t i : g.rows)
            {
                const field& f = fields[i];
                if (!first)
                {
                    const RECT line = {f.box.left + sc(h, 1), f.box.top, f.box.right - sc(h, 1),
                        f.box.top + 1};
                    HBRUSH edge = CreateSolidBrush(RGB(240, 241, 245));
                    FillRect(dc, &line, edge);
                    DeleteObject(edge);
                }
                first = false;
                // What the value of the row takes on the right, which its name and its line stop at.
                const int value = f.kind == row_kind::folder || f.kind == row_kind::file ? 0
                    : f.kind == row_kind::number ? sc(h, 150)
                    : f.kind == row_kind::choice ? sc(h, 170)
                    : f.kind == row_kind::toggle ? sc(h, 60) : sc(h, 200);
                const int wide = f.box.right - f.box.left - sc(h, 28) - value;
                RECT name = {f.box.left + sc(h, 14), f.box.top + sc(h, 11),
                    f.box.left + sc(h, 14) + std::max(sc(h, 60), wide), f.box.top + sc(h, 29)};
                write(dc, tr(f.label), name, color_ink, ui::font_kind::normal, DT_SINGLELINE);
                RECT hint = {name.left, name.bottom, name.right, name.bottom + sc(h, 18)};
                write(dc, tr(std::string(f.label) + "_hint"), hint, color_dim, ui::font_kind::note,
                    DT_SINGLELINE | DT_END_ELLIPSIS);
                if (f.kind == row_kind::toggle)
                {
                    RECT where = {f.box.left, f.box.top, f.box.right - sc(h, 14), f.box.bottom};
                    paint_switch(dc, h, where, typed_choice(f.label) != "no");
                }
                else if (f.kind == row_kind::number && *f.unit)
                {
                    RECT where = {f.box.right - sc(h, 68), f.box.top, f.box.right - sc(h, 14), f.box.bottom};
                    write(dc, tr(f.unit), where, color_dim, ui::font_kind::note,
                        DT_SINGLELINE | DT_VCENTER | DT_RIGHT);
                }
            }
        }
        RestoreDC(dc, saved);
        if (room.footer == 0) return;
        const RECT line = {c.left, c.bottom - room.footer, c.right, c.bottom - room.footer + 1};
        HBRUSH edge = CreateSolidBrush(RGB(228, 231, 238));
        FillRect(dc, &line, edge);
        DeleteObject(edge);
    }

    // ------------------------------------------------------------------------------------------
    // The page of observation, which the window draws whole.

    // Where the moving parts of the page stand: one step every fiftieth of a second.
    int phase = 0;

    void bar(HDC dc, HWND h, const RECT& where, double part, COLORREF color)
    {
        card(dc, where, RGB(236, 238, 242), RGB(236, 238, 242), 3);
        const int width = static_cast<int>((where.right - where.left) *
            std::max(0.0, std::min(1.0, part)));
        if (width <= 0) return;
        const RECT filled = {where.left, where.top, where.left + width, where.bottom};
        card(dc, filled, color, color, 3);
        (void)h;
    }

    void line_between(HDC dc, int x1, int y1, int x2, int y2, COLORREF color, int width, bool dashed)
    {
        HPEN pen = CreatePen(dashed ? PS_DOT : PS_SOLID, width, color);
        const HGDIOBJ old = SelectObject(dc, pen);
        MoveToEx(dc, x1, y1, nullptr);
        LineTo(dc, x2, y2);
        SelectObject(dc, old);
        DeleteObject(pen);
    }

    // A node of the session drawn as a rounded box: a count, what it counts, and its own figures under it.
    void pool_node(HDC dc, HWND h, const RECT& box, const std::wstring& count, const std::wstring& what,
        COLORREF ink, COLORREF fill, COLORREF edge, bool dashed)
    {
        const int radius = sc(h, 10);
        if (dashed)
        {
            HPEN pen = CreatePen(PS_DOT, sc(h, 2), edge);
            const HGDIOBJ old_pen = SelectObject(dc, pen);
            const HGDIOBJ old_brush = SelectObject(dc, GetStockObject(NULL_BRUSH));
            RoundRect(dc, box.left, box.top, box.right, box.bottom, radius, radius);
            SelectObject(dc, old_brush);
            SelectObject(dc, old_pen);
            DeleteObject(pen);
        }
        else
        {
            card(dc, box, fill, edge, 10);
        }
        RECT figure = {box.left, box.top + sc(h, 8), box.right, box.top + sc(h, 34)};
        write(dc, count, figure, ink, ui::font_kind::title, DT_SINGLELINE | DT_CENTER);
        RECT under = {box.left + sc(h, 4), box.top + sc(h, 34), box.right - sc(h, 4), box.bottom - sc(h, 4)};
        write(dc, what, under, color_dim, ui::font_kind::note, DT_CENTER | DT_WORDBREAK);
    }

    /*
        The session: its master, then its students gathered in one node of their own and those waiting to
        join in another, so that a session of two students and a session of two hundred read the same.
        The node of the students carries what the round under way heard of them, which is what a master
        watches: how many it drew for the round and how many have already sent their update.  With a
        subscription alone, this computer is the one student of a master it does not lead.
    */
    void paint_session_card(HDC dc, HWND h, const RECT& box, const json& s)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_session"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        const json& roles = s["roles"];
        const bool leads = roles.is_object() && roles.contains("master");
        const bool joined = roles.is_object() && roles.contains("student");
        if (!leads && !joined)
        {
            RECT where = {box.left + sc(h, 16), box.top + sc(h, 44), box.right - sc(h, 16),
                box.bottom - sc(h, 16)};
            write(dc, tr("no_session_yet"), where, color_dim, ui::font_kind::note, DT_WORDBREAK);
            return;
        }
        // What the pool of the session holds, from the members the master reports one by one.
        int at_work = 0, waiting = 0, in_cohort = 0, contributed = 0;
        if (leads)
        {
            const json& master = roles["master"];
            if (master["pool"].is_array())
                for (const json& m : master["pool"].elements())
                {
                    if (m["joining"].as_bool(false)) { ++waiting; continue; }
                    ++at_work;
                    if (m["in_cohort"].as_bool(false)) ++in_cohort;
                    if (m["contributed"].as_bool(false)) ++contributed;
                }
            else
            {
                at_work = static_cast<int>(master["members"].as_int(0));
            }
            if (master["pending"].is_array())
                waiting += static_cast<int>(master["pending"].size());
        }
        else
        {
            at_work = 1;
        }
        const int cx = (box.left + box.right) / 2;
        const int top = box.top + sc(h, 48);
        const int master_y = top + sc(h, 24);
        // The master breathes while the session runs, at the top of the drawing.
        const int breath = sc(h, 15) + static_cast<int>(sc(h, 3) * (1.0 + std::sin(phase / 24.0)) / 2.0);
        const int node_width = std::min<int>(box.right - box.left - sc(h, 64), sc(h, 212));
        const int node_left = cx - node_width / 2, node_right = cx + node_width / 2;
        const RECT work = {node_left, master_y + sc(h, 58), node_right, master_y + sc(h, 126)};
        const RECT wait = {node_left + sc(h, 30), work.bottom + sc(h, 16), node_right - sc(h, 30),
            work.bottom + sc(h, 62)};
        // The link from the master to the node of its students, with the pulse of what travels it.
        line_between(dc, cx, master_y + breath, cx, work.top, RGB(207, 224, 247), sc(h, 3), false);
        if (at_work > 0)
            for (int i = 0; i < 2; ++i)
            {
                const double at = std::fmod(phase / 90.0 + i * 0.5, 1.0);
                const int y = work.top - static_cast<int>((work.top - master_y - breath) * at);
                dot(dc, cx, y, sc(h, 3), color_student);
            }
        if (waiting > 0)
            line_between(dc, cx, work.bottom, cx, wait.top, RGB(201, 206, 219), sc(h, 2), true);
        dot(dc, cx, master_y, breath, leads ? color_master : color_student);
        dot(dc, cx, master_y, sc(h, 6), RGB(255, 255, 255));
        RECT named = {cx - sc(h, 70), master_y + breath + sc(h, 4), cx + sc(h, 70), master_y + breath + sc(h, 22)};
        write(dc, leads ? tr("label_master") : tr("label_their_master"), named, color_dim,
            ui::font_kind::note, DT_SINGLELINE | DT_CENTER);
        // The students, gathered: their number, and what the round under way heard of them.
        pool_node(dc, h, work, std::to_wstring(at_work),
            leads ? tr("pool_at_work") : tr("label_here"), color_ink, RGB(246, 249, 254),
            RGB(207, 224, 247), false);
        if (leads)
        {
            RECT figures = {work.left + sc(h, 10), work.bottom - sc(h, 22), work.right - sc(h, 10),
                work.bottom - sc(h, 4)};
            write(dc, std::to_wstring(in_cohort) + L" " + tr("pool_drawn") + L"   " +
                std::to_wstring(contributed) + L" " + tr("pool_sent"), figures, color_dim,
                ui::font_kind::note, DT_SINGLELINE | DT_CENTER);
        }
        if (waiting > 0)
            pool_node(dc, h, wait, std::to_wstring(waiting), tr("pool_waiting"), color_dim,
                color_card, RGB(201, 206, 219), true);
        // What the session counts, under a line.
        const RECT rule = {box.left + sc(h, 16), box.bottom - sc(h, 48), box.right - sc(h, 16),
            box.bottom - sc(h, 47)};
        HBRUSH edge = CreateSolidBrush(RGB(240, 241, 245));
        FillRect(dc, &rule, edge);
        DeleteObject(edge);
        const int third = (box.right - box.left - sc(h, 32)) / 3;
        const std::wstring values[3] = {
            std::to_wstring(at_work + waiting) + L" " + tr("word_members"),
            std::to_wstring(leads ? roles["master"]["queued"].as_int(0)
                : roles["student"]["queued"].as_int(0)) + L" " + tr("word_queued"),
            tr("iteration") + L" " + std::to_wstring(leads ? roles["master"]["rounds"].as_int(0)
                : roles["student"]["round"].as_int(0))};
        for (int i = 0; i < 3; ++i)
        {
            RECT where = {box.left + sc(h, 16) + i * third, box.bottom - sc(h, 38),
                box.left + sc(h, 16) + (i + 1) * third, box.bottom - sc(h, 16)};
            write(dc, values[i], where, i == 2 ? color_ink : color_dim, ui::font_kind::note, DT_WORDBREAK);
        }
    }

    // The validated loss of the iterations, its curve, and the strip that says how each one went.
    void paint_loss_card(HDC dc, HWND h, const RECT& box, const json& roles)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_loss"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        std::vector<double> losses;
        std::vector<bool> accepted;
        if (roles.is_object() && roles.contains("master"))
            for (const json& r : roles["master"]["last_rounds"].elements())
            {
                accepted.push_back(r["accepted"].as_bool(false));
                if (r.contains("validated")) losses.push_back(r["validated"].as_double());
            }
        else if (roles.is_object() && roles.contains("student") && roles["student"].contains("local_loss"))
        {
            losses.push_back(roles["student"]["local_loss"].as_double());
            accepted.push_back(true);
        }
        if (losses.empty())
        {
            RECT where = {box.left + sc(h, 16), box.top + sc(h, 40), box.right - sc(h, 16),
                box.bottom - sc(h, 16)};
            write(dc, tr("no_loss_yet"), where, color_dim, ui::font_kind::note, DT_WORDBREAK);
            return;
        }
        const double last = losses.back();
        RECT value = {box.left + sc(h, 16), box.top + sc(h, 32), box.right - sc(h, 16), box.top + sc(h, 62)};
        write(dc, widen(ui::format_decimal(last, 3)), value, color_ink, ui::font_kind::subtitle,
            DT_SINGLELINE);
        if (losses.size() > 1)
        {
            const double delta = last - losses[losses.size() - 2];
            RECT where = {box.left + sc(h, 90), box.top + sc(h, 40), box.right - sc(h, 16),
                box.top + sc(h, 60)};
            write(dc, (delta <= 0 ? std::wstring(L"\x2212 ") : std::wstring(L"+ ")) +
                widen(ui::format_decimal(std::fabs(delta), 3)) + L" " + tr("since_last"), where,
                delta <= 0 ? color_good : color_dim, ui::font_kind::note, DT_SINGLELINE);
        }
        // The curve, from the oldest iteration to the newest, over the room the card leaves.
        const RECT plot = {box.left + sc(h, 16), box.top + sc(h, 68), box.right - sc(h, 16),
            box.bottom - sc(h, 44)};
        double low = losses[0], high = losses[0];
        for (double v : losses)
        {
            low = std::min(low, v);
            high = std::max(high, v);
        }
        if (high - low < 1e-6) high = low + 1.0;
        for (int i = 0; i < 3; ++i)
        {
            const int y = plot.top + (plot.bottom - plot.top) * i / 2;
            const RECT rule = {plot.left, y, plot.right, y + 1};
            HBRUSH grid = CreateSolidBrush(i == 2 ? RGB(236, 238, 242) : RGB(244, 245, 247));
            FillRect(dc, &rule, grid);
            DeleteObject(grid);
        }
        std::vector<POINT> points;
        for (size_t i = 0; i < losses.size(); ++i)
        {
            POINT p;
            p.x = plot.left + static_cast<int>((plot.right - plot.left) *
                (losses.size() == 1 ? 0.5 : static_cast<double>(i) / static_cast<double>(losses.size() - 1)));
            p.y = plot.bottom - static_cast<int>((plot.bottom - plot.top) * (losses[i] - low) / (high - low));
            points.push_back(p);
        }
        HPEN pen = CreatePen(PS_SOLID, sc(h, 2), RGB(22, 36, 79));
        const HGDIOBJ old = SelectObject(dc, pen);
        if (points.size() > 1) Polyline(dc, &points[0], static_cast<int>(points.size()));
        SelectObject(dc, old);
        DeleteObject(pen);
        dot(dc, points.back().x, points.back().y, sc(h, 4), RGB(22, 36, 79));
        // The strip of the iterations: one mark each, green when it was accepted.
        const int strip = box.bottom - sc(h, 34), wide = box.right - box.left - sc(h, 32);
        const size_t marks = std::max<size_t>(accepted.size(), 1);
        int taken = 0;
        for (size_t i = 0; i < accepted.size(); ++i)
        {
            const int width = wide / static_cast<int>(marks) - sc(h, 3);
            const RECT mark = {box.left + sc(h, 16) + taken, strip, box.left + sc(h, 16) + taken + width,
                strip + sc(h, 8)};
            card(dc, mark, accepted[i] ? color_good : RGB(217, 178, 58),
                accepted[i] ? color_good : RGB(217, 178, 58), 2);
            taken += width + sc(h, 3);
        }
        int kept = 0;
        for (size_t i = 0; i < accepted.size(); ++i)
            if (accepted[i]) ++kept;
        RECT caption = {box.left + sc(h, 16), box.bottom - sc(h, 22), box.right - sc(h, 16),
            box.bottom - sc(h, 6)};
        write(dc, std::to_wstring(accepted.size()) + L" " + tr("word_iterations") + L", " +
            std::to_wstring(kept) + L" " + tr("word_accepted"), caption, color_dim, ui::font_kind::note,
            DT_SINGLELINE);
    }

    // What the generation of the dialogues of a distillation has done, and where it stands.
    void paint_generation_card(HDC dc, HWND h, const RECT& box, const json& d)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_generation"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        if (!d.is_object() || !d.contains("step"))
        {
            RECT where = {box.left + sc(h, 16), box.top + sc(h, 36), box.right - sc(h, 16),
                box.bottom - sc(h, 12)};
            write(dc, tr("no_generation"), where, color_dim, ui::font_kind::note, DT_WORDBREAK);
            return;
        }
        const std::string step = d["step"].as_string();
        static const std::vector<std::string> steps = {"preparing", "reading", "downloading", "loading",
            "generating", "done", "stopped", "failed"};
        std::wstring where_it_is = std::find(steps.begin(), steps.end(), step) != steps.end()
            ? tr("step_" + step) : widen(step);
        if (d["teacher"].as_int(0) > 0)
            where_it_is += L", " + tr("teacher_rank") + L" " + std::to_wstring(d["teacher"].as_int()) +
                L" " + tr("of") + L" " + std::to_wstring(d["teachers"].as_int());
        RECT line = {box.left + sc(h, 16), box.top + sc(h, 34), box.right - sc(h, 16), box.top + sc(h, 52)};
        write(dc, where_it_is, line, color_ink, ui::font_kind::normal, DT_SINGLELINE | DT_END_ELLIPSIS);
        const int kept = d["counts"].is_object() ? static_cast<int>(d["counts"]["kept"].as_int(0)) : 0;
        const int target = std::max<int>(1, static_cast<int>(d["target"].as_int(0)));
        const RECT gauge = {box.left + sc(h, 16), box.top + sc(h, 58), box.right - sc(h, 16),
            box.top + sc(h, 64)};
        bar(dc, h, gauge, static_cast<double>(kept) / target, color_master);
        RECT counts = {box.left + sc(h, 16), box.top + sc(h, 68), box.right - sc(h, 16), box.top + sc(h, 86)};
        write(dc, tr("kept") + L" " + std::to_wstring(kept) + L" " + tr("of") + L" " +
            std::to_wstring(d["target"].as_int(0)) + L", " + std::to_wstring(d["held"].as_int(0)) + L" " +
            tr("held"), counts, color_dim, ui::font_kind::note, DT_SINGLELINE | DT_END_ELLIPSIS);
    }

    /*
        What a subscription has spent of its privacy budget: the epsilon the student counts against the
        bound its policy set, which stops its contribution when it is reached.  Nothing is drawn where
        this computer leads alone or where the policy sets no bound.
    */
    // Whether a subscription of this computer counts a budget, which gives it a column of the readings.
    bool roles_hold_budget(const json& roles)
    {
        if (!roles.is_object() || !roles.contains("student")) return false;
        const json& st = roles["student"];
        return st["epsilon_max"].as_double(0) > 0 && st["epsilon"].as_double(-1) >= 0;
    }

    bool paint_budget(HDC dc, HWND h, const RECT& box, const json& roles)
    {
        if (!roles.is_object() || !roles.contains("student")) return false;
        const json& st = roles["student"];
        const double max = st["epsilon_max"].as_double(0), spent = st["epsilon"].as_double(-1);
        if (!(max > 0) || spent < 0) return false;
        RECT name = {box.left, box.top, box.right, box.top + sc(h, 16)};
        write(dc, tr("word_budget"), name, color_dim, ui::font_kind::note, DT_SINGLELINE);
        RECT value = {box.left, box.top + sc(h, 16), box.right, box.top + sc(h, 38)};
        write(dc, std::to_wstring(static_cast<int>(std::lround(std::min(100.0, 100 * spent / max)))) + L" %", value,
            color_ink, ui::font_kind::bold, DT_SINGLELINE);
        const RECT gauge = {box.left, box.top + sc(h, 42), box.right, box.top + sc(h, 48)};
        const double part = spent / max;
        bar(dc, h, gauge, part, part > 0.8 ? RGB(217, 178, 58) : color_student);
        return true;
    }

    /*
        What a subscription exchanged with the relay today, against the daily quota of the policy of this
        computer (D31), which holds its sendings and its downloads until the next day once reached.  Nothing
        is drawn where the policy sets no quota.
    */
    bool roles_hold_transfer(const json& roles)
    {
        if (!roles.is_object() || !roles.contains("student")) return false;
        return roles["student"]["transfer"]["quota"].as_int(0) > 0;
    }

    bool paint_transfer(HDC dc, HWND h, const RECT& box, const json& roles)
    {
        if (!roles_hold_transfer(roles)) return false;
        const json& t = roles["student"]["transfer"];
        const double quota = static_cast<double>(t["quota"].as_int(0));
        const double used = static_cast<double>(std::max<long long>(0, t["bytes"].as_int(0)));
        const double part = std::min(1.0, used / quota);
        RECT name = {box.left, box.top, box.right, box.top + sc(h, 16)};
        write(dc, tr("word_transfer"), name, color_dim, ui::font_kind::note, DT_SINGLELINE);
        RECT value = {box.left, box.top + sc(h, 16), box.right, box.top + sc(h, 38)};
        write(dc, std::to_wstring(static_cast<int>(std::lround(100 * part))) + L" %", value, color_ink,
            ui::font_kind::bold, DT_SINGLELINE);
        const RECT gauge = {box.left, box.top + sc(h, 42), box.right, box.top + sc(h, 48)};
        bar(dc, h, gauge, part, part > 0.8 ? RGB(217, 178, 58) : color_student);
        return true;
    }

    // What this computer gives to the session: its computation and the readings that bound it.
    void paint_gauges_card(HDC dc, HWND h, const RECT& box, const json& s)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_gauges"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        const json& r = s["readings"];
        const double cpu = r["cpu_celsius"].as_double(-1), gpu = r["gpu_celsius"].as_double(-1);
        const double memory = r["memory_available"].as_double(-1);
        const int cap = static_cast<int>(s["cpu_cap"].as_int(0));
        const std::wstring names[3] = {tr("word_intensity"), tr("word_processor"),
            gpu > 0 ? tr("word_card") : tr("word_memory")};
        const std::wstring values[3] = {std::to_wstring(cap) + L" %",
            cpu > 0 ? widen(ui::format_decimal(cpu, 0)) + L"\x00B0" L"C" : L"-",
            gpu > 0 ? widen(ui::format_decimal(gpu, 0)) + L"\x00B0" L"C"
                : (memory >= 0 ? widen(ui::format_decimal(memory * 100, 0)) + L" %" : L"-")};
        const double parts[3] = {cap / 100.0, cpu > 0 ? cpu / 100.0 : 0.0,
            gpu > 0 ? gpu / 100.0 : (memory >= 0 ? memory : 0.0)};
        const COLORREF colors[3] = {color_student, cpu > 75 ? RGB(217, 178, 58) : color_good,
            gpu > 75 ? RGB(217, 178, 58) : color_good};
        // The budget of a subscription, and what it exchanged today under a quota, take a column each beside the
        // readings.
        const bool budget = roles_hold_budget(s["roles"]), transfer = roles_hold_transfer(s["roles"]);
        const int columns = 3 + (budget ? 1 : 0) + (transfer ? 1 : 0);
        const int third = (box.right - box.left - sc(h, 32)) / columns;
        int column = 3;
        const auto place = [&](int at) {
            const int left = box.left + sc(h, 16) + at * third;
            return RECT{left, box.top + sc(h, 36), at + 1 == columns ? box.right - sc(h, 16) :
                left + third - sc(h, 10), box.top + sc(h, 90)};
        };
        if (budget)
            paint_budget(dc, h, place(column++), s["roles"]);
        if (transfer)
            paint_transfer(dc, h, place(column), s["roles"]);
        for (int i = 0; i < 3; ++i)
        {
            const int left = box.left + sc(h, 16) + i * third;
            RECT name = {left, box.top + sc(h, 36), left + third - sc(h, 10), box.top + sc(h, 52)};
            write(dc, names[i], name, color_dim, ui::font_kind::note, DT_SINGLELINE);
            RECT value = {left, box.top + sc(h, 52), left + third - sc(h, 10), box.top + sc(h, 74)};
            write(dc, values[i], value, color_ink, ui::font_kind::bold, DT_SINGLELINE);
            const RECT gauge = {left, box.top + sc(h, 78), left + third - sc(h, 10), box.top + sc(h, 84)};
            bar(dc, h, gauge, parts[i], colors[i]);
        }
    }

    // What the roles did, the newest first.
    void paint_events_card(HDC dc, HWND h, const RECT& box, const json& roles)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_events"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        const json& events = roles.is_object() ? roles["events"] : json();
        int y = box.top + sc(h, 38);
        int shown_here = 0;
        for (size_t k = events.size(); k > 0 && y + sc(h, 20) < box.bottom; --k)
        {
            RECT where = {box.left + sc(h, 16), y, box.right - sc(h, 16), y + sc(h, 20)};
            write(dc, widen(events[k - 1].as_string()), where, color_ink, ui::font_kind::note,
                DT_SINGLELINE | DT_END_ELLIPSIS);
            y += sc(h, 20);
            ++shown_here;
        }
        if (shown_here == 0)
        {
            RECT where = {box.left + sc(h, 16), box.top + sc(h, 38), box.right - sc(h, 16),
                box.bottom - sc(h, 12)};
            write(dc, tr("no_events"), where, color_dim, ui::font_kind::note, DT_WORDBREAK);
        }
    }

    void paint_observation_page(HDC dc, HWND h, const RECT& c, int top)
    {
        const json& s = last_status;
        if (!s.is_object() || !s.contains("compute"))
        {
            RECT box = {c.left, top, c.right, c.bottom};
            card(dc, box, color_card, color_edge);
            RECT where = {c.left + sc(h, 16), top + sc(h, 16), c.right - sc(h, 16), top + sc(h, 60)};
            write(dc, tr("no_service"), where, color_dim, ui::font_kind::normal, DT_WORDBREAK);
            return;
        }
        const int gap = sc(h, 14);
        const int left_width = std::min<int>((c.right - c.left) * 45 / 100, sc(h, 360));
        /*
            The upper row takes what it needs and leaves the events the rest, a short window giving the
            row less: the three cards of the right column share its height, and the session faces them.
        */
        const int tall = std::max<int>(sc(h, 290),
            std::min<int>(sc(h, 404), static_cast<int>(c.bottom - top - sc(h, 120))));
        const RECT session = {c.left, top, c.left + left_width, top + tall};
        const int right = c.left + left_width + gap;
        const int loss_tall = (tall - 2 * gap) * 42 / 100, generation_tall = (tall - 2 * gap) * 24 / 100;
        const RECT loss = {right, top, c.right, top + loss_tall};
        const RECT generation = {right, loss.bottom + gap, c.right, loss.bottom + gap + generation_tall};
        const RECT gauges = {right, generation.bottom + gap, c.right, session.bottom};
        const RECT events = {c.left, session.bottom + gap, c.right, c.bottom};
        paint_session_card(dc, h, session, s);
        paint_loss_card(dc, h, loss, s["roles"]);
        paint_generation_card(dc, h, generation, s["distillation"]);
        paint_gauges_card(dc, h, gauges, s);
        paint_events_card(dc, h, events, s["roles"]);
    }

    void paint_window(HDC dc, HWND h)
    {
        RECT c = {};
        GetClientRect(h, &c);
        RECT page = {rail_width(h), 0, c.right, c.bottom};
        const HBRUSH brush = CreateSolidBrush(color_page);
        FillRect(dc, &page, brush);
        DeleteObject(brush);
        paint_rail(dc, h);
        const RECT area = content_rect(h);
        const int top = paint_header(dc, h, area);
        if (current_page == tab_state)
            paint_state_page(dc, h, area, top);
        else if (current_page == tab_observation)
            paint_observation_page(dc, h, area, top);
        else
            paint_form_page(dc, h, area, top);
    }

    // ------------------------------------------------------------------------------------------
    // Where everything goes.

    void layout(int w, int hh)
    {
        const HWND h = window;
        if (!h) return;
        (void)w;
        (void)hh;
        const RECT c = content_rect(h);
        const int top = c.top + sc(h, 62), pad = sc(h, 12);
        const bool state = current_page == tab_state;
        for (HWND b : {enable_button, disable_button, selftest_button})
            ShowWindow(b, state ? SW_SHOW : SW_HIDE);
        const WPARAM normal = reinterpret_cast<WPARAM>(ui::font(h, ui::font_kind::normal));
        const WPARAM mono = reinterpret_cast<WPARAM>(ui::font(h, ui::font_kind::mono));
        // The fonts first: what measures a button reads the font it carries.
        for (HWND b : {enable_button, disable_button, selftest_button})
            SendMessageW(b, WM_SETFONT, normal, TRUE);
        for (action& a : actions)
            if (a.tab == current_page) SendMessageW(a.button, WM_SETFONT, normal, TRUE);
        if (state)
        {
            // The State page has its own cards: the text of the other pages stays out of it.
            ShowWindow(text, SW_HIDE);
            int rows = 0;
            const std::vector<RECT> places = state_places(h, c, rows);
            const int bar = c.bottom - state_footer(h, c) + sc(h, 16);
            size_t at = 0;
            for (HWND b : {enable_button, disable_button, selftest_button})
            {
                if (at >= places.size()) break;
                const RECT& where = places[at++];
                ui::place(b, where.left, bar + where.top, where.right - where.left,
                    where.bottom - where.top);
            }
            return;
        }
        int fields_here = 0;
        for (const field& f : fields)
            if (f.tab == current_page) ++fields_here;
        const page_space room = space_of_page(h, c, top, fields_here > 0);
        const int footer = room.footer;
        /*
            What the service says of the page: on a card of its own above the cards of the settings, or
            over the whole page when it has none.
        */
        // The State page has its cards and the page of observation is drawn whole: neither keeps a text.
        ShowWindow(text, current_page == tab_observation ? SW_HIDE : SW_SHOW);
        SendMessageW(text, WM_SETFONT, current_page == tab_resources ? mono : normal, TRUE);
        ui::place(text, c.left + pad, top + pad, c.right - c.left - 2 * pad,
            std::max<int>(sc(h, 40), room.status - 2 * pad));
        const int cards_top = room.cards_top, cards_bottom = room.cards_bottom;
        /*
            The cards are laid out once to know what the page takes, which bounds the scrolling; a scroll
            that the bound moved lays them out again, so that what is placed is what is painted.
        */
        const int band = std::max(0, cards_bottom - cards_top);
        std::vector<group_box> groups = page_groups(h, c, room);
        const int reach = std::max(0, page_height - band);
        const int wanted = std::max(0, std::min(scroll, reach));
        if (wanted != scroll)
        {
            scroll = wanted;
            groups = page_groups(h, c, room);
        }
        for (field& f : fields)
        {
            if (f.tab != current_page) continue;
            // A row shows its controls once it is whole inside the band: half a row would place them
            // over the status of the page or over its actions, which no clipping of the painting holds.
            const bool seen = band > 0 && f.box.top >= cards_top && f.box.bottom <= cards_bottom;
            ShowWindow(f.edit, seen && f.kind != row_kind::toggle ? SW_SHOW : SW_HIDE);
            if (f.pick) ShowWindow(f.pick, seen ? SW_SHOW : SW_HIDE);
            if (!seen) continue;
            if (f.kind == row_kind::toggle)
            {
                // The switch is a button the window draws: the keyboard reaches it like any other.
                const int wide = sc(h, 38), high = sc(h, 21);
                ui::place(f.pick, f.box.right - sc(h, 14) - wide,
                    (f.box.top + f.box.bottom) / 2 - high / 2, wide, high);
                continue;
            }
            SendMessageW(f.edit, WM_SETFONT, normal, TRUE);
            const int right = f.box.right - sc(h, 14), height = sc(h, 26);
            if (f.kind == row_kind::folder || f.kind == row_kind::file)
            {
                const int button = sc(h, 92), y = f.box.bottom - sc(h, 36);
                ui::place(f.edit, f.box.left + sc(h, 14), y,
                    right - f.box.left - sc(h, 28) - button - sc(h, 8), height);
                ui::place(f.pick, right - button, y - sc(h, 1), button, sc(h, 28));
            }
            else
            {
                const int width = f.kind == row_kind::number ? sc(h, 82)
                    : f.kind == row_kind::choice ? sc(h, 156) : sc(h, 186);
                const int unit = f.kind == row_kind::number && *f.unit ? sc(h, 54) : 0;
                const int y = (f.box.top + f.box.bottom) / 2 - height / 2;
                // A list opens downwards: the height given to it is the one of its list.
                ui::place(f.edit, right - width - unit, y, width,
                    f.kind == row_kind::choice ? sc(h, 140) : height);
            }
        }
        int rows = 0;
        const std::vector<RECT> places = action_places(h, c, rows);
        const int bar = c.bottom - footer + sc(h, 16);
        size_t at = 0;
        for (action& a : actions)
        {
            if (a.tab != current_page || at >= places.size()) continue;
            const RECT& where = places[at++];
            ui::place(a.button, where.left, bar + where.top, where.right - where.left,
                where.bottom - where.top);
        }
        /*
            The bar of the scrolling at the end: showing or hiding it changes the frame of the window,
            which lays the page out again from inside this call, and whatever follows would work from a
            client rectangle that no longer holds.
        */
        SCROLLINFO info = {sizeof(info)};
        info.fMask = SIF_RANGE | SIF_PAGE | SIF_POS;
        info.nMin = 0;
        info.nMax = std::max(0, page_height - 1);
        info.nPage = static_cast<UINT>(std::max(1, band));
        info.nPos = scroll;
        SetScrollInfo(h, SB_VERT, &info, TRUE);
        ShowScrollBar(h, SB_VERT, fields_here > 0 && band > 0 && page_height > band);
    }

    // The timer of the moving parts: on with the page of observation shown, off everywhere else.
    void set_motion(HWND h)
    {
        if (current_page == tab_observation && IsWindowVisible(h)) SetTimer(h, motion_timer, 50, nullptr);
        else KillTimer(h, motion_timer);
    }

    void select_page(HWND h, int which)
    {
        if (which < 0 || which >= tab_count || which == current_page) return;
        current_page = which;
        scroll = 0;
        set_motion(h);
        show_tab_controls(current_page);
        RECT c = {};
        GetClientRect(h, &c);
        layout(c.right, c.bottom);
        if (current_page == tab_data) policy_filled = false;
        shown.clear();
        InvalidateRect(h, nullptr, FALSE);
        refresh();
    }

    LRESULT CALLBACK window_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
    {
        switch (msg)
        {
            case WM_CREATE:
            {
                text = CreateWindowExW(0, L"EDIT", L"",
                    WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE | ES_READONLY, 0, 0, 0, 0, h,
                    reinterpret_cast<HMENU>(id_text), nullptr, nullptr);
                enable_button = ui::button(h, tr("enable"), id_enable, BS_OWNERDRAW);
                disable_button = ui::button(h, tr("disable"), id_disable, BS_OWNERDRAW);
                selftest_button = ui::button(h, tr("selftest"), id_selftest, BS_OWNERDRAW);
                for (size_t i = 0; i < fields.size(); ++i)
                {
                    field& f = fields[i];
                    const int id = static_cast<int>(id_field0 + static_cast<int>(i));
                    if (f.kind == row_kind::choice)
                    {
                        f.edit = ui::combo(h, id);
                        if (std::string(f.label) == "protection")
                            for (const char* level : {"protection_0", "protection_1", "protection_2", "protection_3"})
                                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(tr(level).c_str()));
                        for (const std::wstring& value : typed_list(widen(f.values)))
                            SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(value.c_str()));
                        SendMessageW(f.edit, CB_SELECTSTRING, static_cast<WPARAM>(-1),
                            reinterpret_cast<LPARAM>(widen(f.initial).c_str()));
                    }
                    else
                    {
                        f.edit = ui::edit(h, widen(f.initial), id);
                    }
                    if (f.kind == row_kind::folder || f.kind == row_kind::file || f.kind == row_kind::toggle)
                    {
                        f.pick = ui::button(h, f.kind == row_kind::toggle ? L"" : tr("choose"),
                            static_cast<int>(id_pick0 + static_cast<int>(i)), BS_OWNERDRAW);
                        ShowWindow(f.pick, SW_HIDE);
                    }
                    ShowWindow(f.edit, SW_HIDE);
                }
                for (size_t i = 0; i < actions.size(); ++i)
                {
                    action& a = actions[i];
                    a.button = ui::button(h, tr(a.label), static_cast<int>(id_action0 + static_cast<int>(i)),
                        BS_OWNERDRAW);
                    ShowWindow(a.button, SW_HIDE);
                }
                show_tab_controls(current_page);
                SetTimer(h, refresh_timer, 1000, nullptr);
                return 0;
            }
            case WM_SIZE:
                layout(LOWORD(lp), HIWORD(lp));
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT:
            {
                PAINTSTRUCT ps = {};
                const HDC dc0 = BeginPaint(h, &ps);
                RECT c = {};
                GetClientRect(h, &c);
                // Painted on a bitmap of its own, so that a resizing shows no flicker.
                const HDC dc = CreateCompatibleDC(dc0);
                const HBITMAP bmp = CreateCompatibleBitmap(dc0, c.right, c.bottom);
                const HGDIOBJ old = SelectObject(dc, bmp);
                paint_window(dc, h);
                BitBlt(dc0, 0, 0, c.right, c.bottom, dc, 0, 0, SRCCOPY);
                SelectObject(dc, old);
                DeleteObject(bmp);
                DeleteDC(dc);
                EndPaint(h, &ps);
                return 0;
            }
            case WM_LBUTTONDOWN:
            {
                const int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
                if (x < rail_width(h))
                {
                    for (int i : shown_tabs())
                    {
                        const RECT r = rail_item(h, i);
                        if (y >= r.top && y < r.bottom) { select_page(h, i); break; }
                    }
                    return 0;
                }
                return 0;
            }
            case WM_MOUSEWHEEL:
            {
                // A page that scrolls nothing leaves the wheel to the text it holds.
                if (page_height <= 0) break;
                scroll -= GET_WHEEL_DELTA_WPARAM(wp) * sc(h, 48) / WHEEL_DELTA;
                RECT c = {};
                GetClientRect(h, &c);
                layout(c.right, c.bottom);
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            }
            case WM_VSCROLL:
            {
                SCROLLINFO info = {sizeof(info)};
                info.fMask = SIF_ALL;
                GetScrollInfo(h, SB_VERT, &info);
                const int step = static_cast<int>(info.nPage) / 8;
                switch (LOWORD(wp))
                {
                    case SB_LINEUP: scroll -= step; break;
                    case SB_LINEDOWN: scroll += step; break;
                    case SB_PAGEUP: scroll -= static_cast<int>(info.nPage); break;
                    case SB_PAGEDOWN: scroll += static_cast<int>(info.nPage); break;
                    case SB_TOP: scroll = 0; break;
                    case SB_BOTTOM: scroll = page_height; break;
                    case SB_THUMBTRACK:
                    case SB_THUMBPOSITION: scroll = info.nTrackPos; break;
                    default: return 0;
                }
                RECT c = {};
                GetClientRect(h, &c);
                layout(c.right, c.bottom);
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            }
            case WM_MOUSEMOVE:
            {
                const int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
                int over = -1;
                if (x < rail_width(h))
                    for (int i : shown_tabs())
                    {
                        const RECT r = rail_item(h, i);
                        if (y >= r.top && y < r.bottom) { over = i; break; }
                    }
                if (over != hovered_page)
                {
                    hovered_page = over;
                    RECT rail = {0, 0, rail_width(h), 10000};
                    InvalidateRect(h, &rail, FALSE);
                }
                if (!tracking_mouse)
                {
                    TRACKMOUSEEVENT t = {sizeof(t), TME_LEAVE, h, 0};
                    tracking_mouse = TrackMouseEvent(&t) != FALSE;
                }
                return 0;
            }
            case WM_MOUSELEAVE:
                tracking_mouse = false;
                if (hovered_page != -1)
                {
                    hovered_page = -1;
                    RECT rail = {0, 0, rail_width(h), 10000};
                    InvalidateRect(h, &rail, FALSE);
                }
                return 0;
            case WM_CTLCOLORBTN:
            {
                // What a drawn button erases with, outside the rounded face the window paints.
                if (!card_brush) card_brush = CreateSolidBrush(color_card);
                SetBkColor(reinterpret_cast<HDC>(wp), color_card);
                return reinterpret_cast<LRESULT>(card_brush);
            }
            case WM_CTLCOLORSTATIC:
            case WM_CTLCOLOREDIT:
            {
                // The fields and the texts sit on the card of their page.
                if (!card_brush) card_brush = CreateSolidBrush(color_card);
                SetBkColor(reinterpret_cast<HDC>(wp), color_card);
                SetTextColor(reinterpret_cast<HDC>(wp), color_ink);
                return reinterpret_cast<LRESULT>(card_brush);
            }
            case WM_COMMAND:
                if (LOWORD(wp) == id_enable) admin(L"enable on");
                else if (LOWORD(wp) == id_disable) admin(L"enable off");
                else if (LOWORD(wp) == id_selftest) admin(L"selftest");
                else if (LOWORD(wp) >= id_action0 && LOWORD(wp) < id_action0 + static_cast<int>(actions.size()) &&
                         HIWORD(wp) == BN_CLICKED)
                    on_action(actions[static_cast<size_t>(LOWORD(wp) - id_action0)].label);
                // A teacher is taken when its list closes on it, never while the arrows go through a closed list.
                else if (LOWORD(wp) >= id_field0 && LOWORD(wp) < id_field0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == CBN_CLOSEUP &&
                         std::string(fields[static_cast<size_t>(LOWORD(wp) - id_field0)].label) == "teacher_pick")
                    add_teacher(fields[static_cast<size_t>(LOWORD(wp) - id_field0)]);
                // The arrows going through the closed list leave it showing no teacher, which none was taken.
                else if (LOWORD(wp) >= id_field0 && LOWORD(wp) < id_field0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == CBN_SELCHANGE &&
                         std::string(fields[static_cast<size_t>(LOWORD(wp) - id_field0)].label) == "teacher_pick" &&
                         !SendMessageW(reinterpret_cast<HWND>(lp), CB_GETDROPPEDSTATE, 0, 0))
                    SendMessageW(reinterpret_cast<HWND>(lp), CB_SETCURSEL, static_cast<WPARAM>(-1), 0);
                else if (LOWORD(wp) >= id_pick0 && LOWORD(wp) < id_pick0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == BN_CLICKED &&
                         fields[static_cast<size_t>(LOWORD(wp) - id_pick0)].kind == row_kind::toggle)
                {
                    // The switch of the row: its field holds the value the requests read.
                    field& f = fields[static_cast<size_t>(LOWORD(wp) - id_pick0)];
                    const bool on = typed_choice(f.label) != "no";
                    SetWindowTextW(f.edit, on ? L"no" : L"yes");
                    SendMessageW(f.edit, EM_SETMODIFY, TRUE, 0);
                    InvalidateRect(h, nullptr, FALSE);
                }
                else if (LOWORD(wp) >= id_pick0 && LOWORD(wp) < id_pick0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == BN_CLICKED)
                {
                    /*
                        A folder chosen is added to what the row holds: a row that names one folder takes
                        its place, a row that names a list keeps the folders it already has.
                    */
                    field& f = fields[static_cast<size_t>(LOWORD(wp) - id_pick0)];
                    if (f.kind == row_kind::file)
                    {
                        // The file of a model taken up: the dialog of Windows, under the folder it holds.
                        wchar_t chosen[1024] = L"";
                        const std::wstring held = field_text(f.label);
                        if (held.size() < 1000) wcscpy_s(chosen, 1024, held.c_str());
                        OPENFILENAMEW open = {};
                        open.lStructSize = sizeof(open);
                        open.hwndOwner = h;
                        open.lpstrFilter = L"parameters.bin\0parameters.bin\0*.bin\0*.bin\0\0";
                        open.lpstrFile = chosen;
                        open.nMaxFile = 1024;
                        open.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
                        if (GetOpenFileNameW(&open))
                        {
                            SetWindowTextW(f.edit, chosen);
                            SendMessageW(f.edit, EM_SETMODIFY, TRUE, 0);
                        }
                        return 0;
                    }
                    const std::wstring current = field_text(f.label);
                    const std::wstring picked = ui::choose_folder(h, typed_list(current).empty()
                        ? std::wstring() : typed_list(current).front());
                    if (picked.empty()) return 0;
                    const bool one = f.single;
                    std::wstring value = picked;
                    if (!one && !current.empty())
                    {
                        value = current;
                        bool already = false;
                        for (const std::wstring& folder : typed_list(current))
                            if (_wcsicmp(folder.c_str(), picked.c_str()) == 0) already = true;
                        if (!already) value += L"; " + picked;
                    }
                    SetWindowTextW(f.edit, value.c_str());
                    SendMessageW(f.edit, EM_SETMODIFY, TRUE, 0);
                }
                return 0;
            case WM_DRAWITEM:
            {
                const DRAWITEMSTRUCT* d = reinterpret_cast<const DRAWITEMSTRUCT*>(lp);
                if (d->CtlType != ODT_BUTTON) break;
                // The button of a switch is the switch: the window paints it from the value of its row.
                if (d->CtlID >= static_cast<UINT>(id_pick0) &&
                    d->CtlID < static_cast<UINT>(id_pick0) + fields.size() &&
                    fields[d->CtlID - static_cast<UINT>(id_pick0)].kind == row_kind::toggle)
                {
                    const field& f = fields[d->CtlID - static_cast<UINT>(id_pick0)];
                    RECT where = d->rcItem;
                    HBRUSH page = CreateSolidBrush(color_card);
                    FillRect(d->hDC, &where, page);
                    DeleteObject(page);
                    paint_switch(d->hDC, h, where, typed_choice(f.label) != "no");
                    if ((d->itemState & ODS_FOCUS) != 0)
                    {
                        RECT ring = {where.left - sc(h, 3), where.top - sc(h, 3), where.right + sc(h, 3),
                            where.bottom + sc(h, 3)};
                        DrawFocusRect(d->hDC, &ring);
                    }
                    return TRUE;
                }
                /*
                    The first action of a page is the one it is there for: it carries the navy of the
                    component, the others a white face and a thin edge.  A button pressed or under the
                    mouse darkens.
                */
                // The action a page is there for: the first of its own, and the computation on the State page.
                const bool first = d->CtlID == static_cast<UINT>(id_enable) ||
                    d->CtlID == static_cast<UINT>(id_action0) ||
                    (d->CtlID > static_cast<UINT>(id_action0) &&
                     d->CtlID < static_cast<UINT>(id_action0 + static_cast<int>(actions.size())) &&
                     actions[d->CtlID - static_cast<UINT>(id_action0)].tab !=
                         actions[d->CtlID - static_cast<UINT>(id_action0) - 1].tab);
                const bool pressed = (d->itemState & ODS_SELECTED) != 0;
                const bool off = (d->itemState & ODS_DISABLED) != 0;
                COLORREF face = first ? RGB(22, 36, 79) : RGB(253, 253, 254);
                COLORREF edge = first ? RGB(22, 36, 79) : RGB(211, 215, 224);
                COLORREF ink = first ? RGB(255, 255, 255) : RGB(31, 36, 48);
                if (pressed)
                {
                    face = first ? RGB(14, 25, 58) : RGB(240, 242, 246);
                    edge = first ? RGB(14, 25, 58) : RGB(190, 196, 208);
                }
                if (off)
                {
                    face = first ? RGB(148, 157, 177) : RGB(248, 249, 251);
                    edge = RGB(219, 223, 231);
                    ink = first ? RGB(255, 255, 255) : RGB(146, 154, 169);
                }
                card(d->hDC, d->rcItem, face, edge, 7);
                const int length = GetWindowTextLengthW(d->hwndItem);
                std::wstring label(static_cast<size_t>(length) + 1, L'\0');
                label.resize(static_cast<size_t>(GetWindowTextW(d->hwndItem, &label[0], length + 1)));
                RECT where = d->rcItem;
                write(d->hDC, label, where, ink, ui::font_kind::normal,
                    DT_SINGLELINE | DT_CENTER | DT_VCENTER);
                if ((d->itemState & ODS_FOCUS) != 0)
                {
                    RECT ring = {d->rcItem.left + sc(h, 3), d->rcItem.top + sc(h, 3),
                        d->rcItem.right - sc(h, 3), d->rcItem.bottom - sc(h, 3)};
                    DrawFocusRect(d->hDC, &ring);
                }
                return TRUE;
            }
            case WM_GETMINMAXINFO:
            {
                // Under this size a page has no room for its status, its cards and its actions at once.
                MINMAXINFO* mm = reinterpret_cast<MINMAXINFO*>(lp);
                RECT want = {0, 0, sc(h, 820), sc(h, 560)};
                AdjustWindowRectEx(&want, static_cast<DWORD>(GetWindowLongPtrW(h, GWL_STYLE)), FALSE,
                    static_cast<DWORD>(GetWindowLongPtrW(h, GWL_EXSTYLE)));
                mm->ptMinTrackSize.x = want.right - want.left;
                mm->ptMinTrackSize.y = want.bottom - want.top;
                return 0;
            }
            case WM_DPICHANGED:
            {
                const RECT* r = reinterpret_cast<const RECT*>(lp);
                SetWindowPos(h, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                    SWP_NOZORDER | SWP_NOACTIVATE);
                return 0;
            }
            case WM_TIMER:
                if (wp == motion_timer)
                {
                    ++phase;
                    if (current_page == tab_observation && IsWindowVisible(h))
                    {
                        const RECT area = content_rect(h);
                        RECT moving = {area.left, area.top, area.right, area.bottom};
                        InvalidateRect(h, &moving, FALSE);
                    }
                    return 0;
                }
                refresh();
                return 0;
            case WM_SHOWWINDOW:
                set_motion(h);
                return 0;
            case WM_CLOSE:
                ShowWindow(h, SW_HIDE);
                KillTimer(h, motion_timer);
                return 0;
        }
        return DefWindowProcW(h, msg, wp, lp);
    }

    void show_window(HINSTANCE instance)
    {
        if (!window)
        {
            WNDCLASSW wc = {};
            wc.lpfnWndProc = window_proc;
            wc.hInstance = instance;
            wc.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(IDI_APP));
            wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
            wc.hbrBackground = nullptr;
            wc.lpszClassName = L"AlbireoTrainingWindow";
            RegisterClassW(&wc);
            window = CreateWindowExW(0, wc.lpszClassName, L"Albireo-Training",
                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT, 1000, 700, nullptr, nullptr,
                instance, nullptr);
            // The icon of the title bar and of the list of windows.
            const HICON big = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
                GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
            const HICON small_icon = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
                GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));
            if (big) SendMessageW(window, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(big));
            if (small_icon) SendMessageW(window, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(small_icon));
        }
        ShowWindow(window, IsIconic(window) ? SW_RESTORE : SW_SHOW);
        SetForegroundWindow(window);
        shown.clear();
        policy_filled = false;
        refresh();
    }

    /*
        The icon of the notification area, drawn as Albireo draws its own: its frame at rest, lit while the
        component computes, gray while the service does not answer or the component is off, marked while an
        update is ready to install, the component off or not. While it computes, the icon shows its frame at rest
        and its lit frame in turn, 600 ms each, when Windows plays its animations; while an update installs, its
        gray and its frame at rest, the tooltip naming the step the installer wrote (window_model::view_of_icon()).
        Its tooltip names the product, its version and what it does. Its menu checks the updates at once and says
        in a few words what the last check found. The icon reads the service every five seconds, and
        the size and the time of writing of its program file once a minute, the version in its bytes when
        they changed: once an update replaced the program and the service of that version answers, the
        installation completed, and the icon starts the new program once, which takes its place (--replace)
        and tells the user once (--updated). An icon the shell did not take is added again at each reading.
    */
    enum { frame_rest, frame_busy, frame_off, frame_update, frame_count };
    const int frame_ids[frame_count] = {IDI_TRAY, IDI_TRAY_BUSY, IDI_TRAY_OFF, IDI_TRAY_UPDATE};
    const UINT blink_ms = 600, state_ms = 5000;
    const UINT taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");

    struct notification_icon
    {
        NOTIFYICONDATAW nid = {};
        HICON frames[frame_count] = {};
        int frames_size = 0, shown = -1, rest = frame_off, lit = frame_off;
        bool blinking = false, lit_now = false;
        bool added = false;           // the shell took the icon
        bool version_4 = false;       // the shell sends the events of the version 4 (WM_CONTEXTMENU)
        std::wstring tip;
        ULONGLONG version_checked = 0;
        unsigned long long file_size = 0, file_time = 0;
        std::string file_version;     // the version of the program file, as its size and its time last read it
        std::string relaunched;       // the version whose program this icon started
        std::string updated_from;     // the version an update replaced, told once the service answers
        std::string ready;            // the version of an update ready to install
        std::string check, check_error;   // what the last check of the updates says (window_model::icon_view)
        std::string download;         // the version whose download waits for a connection that is not metered
        ULONGLONG fast_until = 0;     // after a check asked from the menu, the service read every second until then
    } icon;

    HICON frame_icon(int f)
    {
        const int size = GetSystemMetrics(SM_CXSMICON);
        if (size != icon.frames_size)
        {
            for (HICON& h : icon.frames)
            {
                if (h) DestroyIcon(h);
                h = nullptr;
            }
            icon.frames_size = size;
        }
        if (!icon.frames[f])
            icon.frames[f] = static_cast<HICON>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(frame_ids[f]),
                IMAGE_ICON, size, size, LR_DEFAULTCOLOR));
        return icon.frames[f];
    }

    // Every change gives the shell the tooltip again with NIF_SHOWTIP: an icon of the version 4 without it shows
    // an empty bubble on Windows 11.
    void modify_icon(UINT flags)
    {
        icon.nid.uFlags = flags | NIF_TIP | NIF_SHOWTIP;
        Shell_NotifyIconW(NIM_MODIFY, &icon.nid);
    }

    void show_frame(int f)
    {
        if (f == icon.shown) return;
        icon.shown = f;
        icon.nid.hIcon = frame_icon(f);
        modify_icon(NIF_ICON);
    }

    // Whether Windows plays its animations (Settings, Accessibility, Visual effects), which the blinking follows.
    bool animations_on()
    {
        BOOL on = TRUE;
        return !SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &on, 0) || on != FALSE;
    }

    void set_icon(int rest, int lit, bool working)
    {
        icon.rest = rest;
        icon.lit = lit;
        const bool blink = working && animations_on();
        if (blink != icon.blinking)
        {
            icon.blinking = blink;
            icon.lit_now = blink;
            if (blink) SetTimer(icon.nid.hWnd, blink_timer, blink_ms, nullptr);
            else KillTimer(icon.nid.hWnd, blink_timer);
        }
        show_frame(blink ? (icon.lit_now ? lit : rest) : working ? lit : rest);
    }

    void blink_icon()
    {
        if (!icon.blinking) return;
        icon.lit_now = !icon.lit_now;
        show_frame(icon.lit_now ? icon.lit : icon.rest);
    }

    // The product and its version first, then what it does; the shell keeps 127 characters, the first line stays.
    void set_tooltip(const std::wstring& state)
    {
        std::wstring t = L"Albireo-Training " + widen(ALBIREO_TRAINING_VERSION);
        if (!state.empty())
            t += L"\n" + state;
        if (t.size() > 127)
            t.resize(127);
        icon.tip = t;
        if (t == icon.nid.szTip) return;
        wcsncpy(icon.nid.szTip, t.c_str(), 127);
        icon.nid.szTip[127] = 0;
        modify_icon(0);
    }

    // Adds the icon to the notification area, at the start, when Explorer starts again and while the shell did not
    // take it, as it stands; an icon the shell took without saying so goes first.
    void add_icon(HWND h)
    {
        Shell_NotifyIconW(NIM_DELETE, &icon.nid);
        icon.nid = NOTIFYICONDATAW();
        icon.nid.cbSize = sizeof(icon.nid);
        icon.nid.hWnd = h;
        icon.nid.uID = 1;
        icon.nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP;
        icon.nid.uCallbackMessage = tray_message;
        if (icon.shown < 0) icon.shown = frame_off;
        icon.nid.hIcon = frame_icon(icon.shown);
        if (icon.tip.empty()) icon.tip = L"Albireo-Training " + widen(ALBIREO_TRAINING_VERSION);
        wcsncpy(icon.nid.szTip, icon.tip.c_str(), 127);
        icon.nid.szTip[127] = 0;
        icon.added = Shell_NotifyIconW(NIM_ADD, &icon.nid) != FALSE;
        icon.nid.uVersion = NOTIFYICON_VERSION_4;
        icon.version_4 = icon.added && Shell_NotifyIconW(NIM_SETVERSION, &icon.nid) != FALSE;
    }

    // The program file of the icon in its folder, whatever name an update set the one that runs aside under.
    std::string program_file()
    {
        return join_path(parent_path(executable_path()), "albireo-training.exe");
    }

    /*
        The version of the program file of the icon, read once a minute at most, and from the bytes of the file
        only when its size or its time of writing changed: the loader of Windows answers for the program that
        runs, under the path an update gave the new file. The file read first is the program that runs.
    */
    std::string program_file_version()
    {
        const ULONGLONG now = GetTickCount64();
        if (icon.version_checked && now - icon.version_checked < 60000) return icon.file_version;
        icon.version_checked = now;
        WIN32_FILE_ATTRIBUTE_DATA a = {};
        if (!GetFileAttributesExW(widen(program_file()).c_str(), GetFileExInfoStandard, &a))
            return icon.file_version;
        const unsigned long long size = static_cast<unsigned long long>(a.nFileSizeHigh) << 32 | a.nFileSizeLow,
            written = static_cast<unsigned long long>(a.ftLastWriteTime.dwHighDateTime) << 32 |
                a.ftLastWriteTime.dwLowDateTime;
        if (size == icon.file_size && written == icon.file_time) return icon.file_version;
        // A file that cannot be read now (held by a scanner) is read again at the next minute.
        std::string bytes;
        const bool first = icon.file_time == 0;
        if (!first && !read_file(program_file(), bytes, 64u << 20)) return icon.file_version;
        icon.file_size = size;
        icon.file_time = written;
        icon.file_version = first ? std::string(ALBIREO_TRAINING_VERSION) : albireo::pe_file_version(bytes);
        return icon.file_version;
    }

    /*
        The progress of an update that the installer writes in the data folder, which the users read and SYSTEM and
        the administrators alone write; null without it. runs tells whether the process it names still runs, a
        process that refuses to be opened being one that runs.
    */
    json read_update_progress(bool& runs)
    {
        runs = false;
        PWSTR folder = nullptr;
        std::string data;
        if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_ProgramData, 0, nullptr, &folder)) && folder)
            data = narrow(folder);
        if (folder)
            CoTaskMemFree(folder);
        std::string text;
        if (data.empty() ||
                !read_file(join_path(join_path(data, "Albireo-Training"), "setup-progress.json"), text, 4096))
            return json();
        const json p = json::parse_or_null(text);
        const long long pid = p["pid"].as_int(0);
        if (pid > 0 && pid <= 0xFFFFFFFFll)
        {
            const HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
            runs = h ? WaitForSingleObject(h, 0) == WAIT_TIMEOUT : GetLastError() == ERROR_ACCESS_DENIED;
            if (h)
                CloseHandle(h);
        }
        return p;
    }

    int frame_of(albireo::training::window_model::icon_frame f)
    {
        using albireo::training::window_model::icon_frame;
        return f == icon_frame::busy ? frame_busy : f == icon_frame::off ? frame_off :
            f == icon_frame::update ? frame_update : frame_rest;
    }

    // The state of the icon under the product and its version, then the update ready to install.
    std::wstring tooltip_of(const albireo::training::window_model::icon_view& v)
    {
        std::wstring t;
        if (v.state == "tip_installing")
        {
            std::wstring step = tr("install_step_" + v.step);
            if (v.percent >= 0)
                step += L", " + std::to_wstring(v.percent) + L" %";
            t = say("tip_installing", {{L"{v}", widen(v.version)}, {L"{s}", step}});
        }
        else if (v.state == "update_installing")
        {
            t = say("update_installing", {{L"{v}", widen(v.version)}});
        }
        else
        {
            t = tr(v.state);
        }
        if (!v.ready.empty())
            t += L"\n" + say(v.ready_automatic ? "update_ready" : "update_ready_menu", {{L"{v}", widen(v.ready)}});
        return t;
    }

    // The service as the icon tells it, an update under way while the service is away, and an update of the program,
    // which the new icon takes over.
    void read_state()
    {
        if (!icon.added)
            add_icon(icon.nid.hWnd);
        json request = json::object(), s;
        request["type"] = "status";
        // A service that answers without the state of the computation is starting: an update may still be under way.
        const bool answered = ask_service(request, s) && s.contains("compute");
        bool runs = false;
        const json progress = answered ? json() : read_update_progress(runs);
        const albireo::training::window_model::icon_view view = albireo::training::window_model::view_of_icon(
            answered ? s : json(), progress, static_cast<long long>(std::time(nullptr)), runs);
        icon.ready = view.ready;
        icon.check = view.check;
        icon.check_error = view.check_error;
        icon.download = view.download;
        if (!answered)
        {
            set_icon(frame_of(view.first), frame_of(view.second), view.blink);
            set_tooltip(tooltip_of(view));
            return;
        }
        // A program an update replaced takes over once the service of its version answers, which says that the
        // installation completed: an installation that puts the former version back finds its file free.
        const std::string replaced = program_file_version();
        if (compare_versions(replaced, ALBIREO_TRAINING_VERSION) > 0 &&
                compare_versions(s["version"].as_string(), replaced) == 0 && icon.relaunched != replaced)
        {
            icon.relaunched = replaced;
            const std::wstring exe = widen(program_file());
            std::wstring line = L"\"" + exe + L"\" --replace --updated " + widen(ALBIREO_TRAINING_VERSION);
            STARTUPINFOW si = {};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi = {};
            if (CreateProcessW(exe.c_str(), &line[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
            {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
            }
        }
        if (!icon.updated_from.empty())
        {
            NOTIFYICONDATAW n = icon.nid;
            n.uFlags = NIF_INFO | NIF_TIP | NIF_SHOWTIP;
            std::wstring text = tr("updated_text");
            const auto put = [&](const std::wstring& mark, const std::wstring& value) {
                const size_t at = text.find(mark);
                if (at != std::wstring::npos) text.replace(at, mark.size(), value);
            };
            put(L"{o}", widen(icon.updated_from));
            put(L"{v}", widen(ALBIREO_TRAINING_VERSION));
            wcsncpy(n.szInfoTitle, tr("updated_title").substr(0, 63).c_str(), 63);
            n.szInfoTitle[63] = 0;
            wcsncpy(n.szInfo, text.substr(0, 255).c_str(), 255);
            n.szInfo[255] = 0;
            n.dwInfoFlags = NIIF_INFO | NIIF_RESPECT_QUIET_TIME;
            Shell_NotifyIconW(NIM_MODIFY, &n);
            icon.updated_from.clear();
        }
        set_icon(frame_of(view.first), frame_of(view.second), view.blink);
        set_tooltip(tooltip_of(view));
    }

    LRESULT CALLBACK tray_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
    {
        if (msg == open_message)
        {
            show_window(GetModuleHandleW(nullptr));
            return 0;
        }
        if (msg == replace_message)
        {
            PostQuitMessage(0);
            return 0;
        }
        if (msg == taskbar_created && taskbar_created != 0)
        {
            add_icon(h);
            return 0;
        }
        if (msg == WM_TIMER && (wp == state_timer || wp == blink_timer))
        {
            if (wp == blink_timer)
            {
                blink_icon();
                return 0;
            }
            read_state();
            if (icon.fast_until && GetTickCount64() >= icon.fast_until)
            {
                icon.fast_until = 0;
                SetTimer(h, state_timer, state_ms, nullptr);
            }
            return 0;
        }
        const UINT event = LOWORD(lp);
        if (msg == tray_message && (event == NIN_SELECT || event == NIN_KEYSELECT || event == WM_LBUTTONDBLCLK))
        {
            show_window(GetModuleHandleW(nullptr));
            return 0;
        }
        // The shell of the version 4 sends WM_CONTEXTMENU after the buttons of the mouse: the menu opens once.
        if (msg == tray_message && event == (icon.version_4 ? WM_CONTEXTMENU : WM_RBUTTONUP))
        {
            // The version the menu offers, which the readings of the service during the menu leave as it is.
            const std::string offered = icon.ready;
            HMENU menu = CreatePopupMenu();
            AppendMenuW(menu, MF_STRING, id_open, tr("open").c_str());
            if (!offered.empty())
                AppendMenuW(menu, MF_STRING, id_update, say("install_update", {{L"{v}", widen(offered)}}).c_str());
            // The check of the updates, and under it what the last one says in a few words, whose entry opens its
            // whole text.
            const std::string checked = icon.check, failure = icon.check_error, metered = icon.download;
            if (checked != "off")
            {
                AppendMenuW(menu, MF_STRING, id_check, tr("check_updates").c_str());
                if (checked == "checking" || checked == "unreachable" || checked == "not_published" ||
                        checked == "download" || checked == "metered" || checked == "failed" ||
                        checked == "waits_for_albireo")
                    AppendMenuW(menu, MF_STRING | (failure.empty() ? MF_GRAYED : 0), id_check_failure,
                        (L"      " + tr("check_" + checked)).c_str());
                // A download that waits for a connection that is not metered, which an administrator may make now.
                if (checked == "metered" && !metered.empty())
                    AppendMenuW(menu, MF_STRING, id_download,
                        (L"      " + say("download_metered", {{L"{v}", widen(metered)}})).c_str());
            }
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_STRING, id_quit, tr("quit").c_str());
            // The shell of the version 4 gives where the menu opens, under the icon when the keyboard opens it.
            POINT p = {GET_X_LPARAM(wp), GET_Y_LPARAM(wp)};
            if (!icon.version_4)
                GetCursorPos(&p);
            SetForegroundWindow(h);
            const UINT cmd = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, p.x, p.y, 0, h, nullptr);
            // The menu of an icon closes at a click elsewhere once its window received a message.
            PostMessageW(h, WM_NULL, 0, 0);
            DestroyMenu(menu);
            if (cmd == id_open) show_window(GetModuleHandleW(nullptr));
            else if (cmd == id_quit) PostQuitMessage(0);
            else if (cmd == id_check)
            {
                // Any user asks: the service reads the feed once a minute at most, and the icon says the outcome.
                json q = json::object(), answer;
                q["type"] = "update_check";
                if (!ask_service(q, answer))
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                }
                else
                {
                    icon.fast_until = GetTickCount64() + 30000;
                    SetTimer(h, state_timer, 1000, nullptr);
                }
            }
            else if (cmd == id_check_failure && !failure.empty())
            {
                MessageBoxW(nullptr, widen(failure).c_str(), tr("update_error").c_str(), MB_ICONWARNING);
            }
            else if (cmd == id_download)
            {
                // Through the elevated copy too: no check downloads on its own while the connection is metered.
                json requests = json::array(), q = json::object();
                q["type"] = "update_download";
                q["version"] = metered;
                requests.push_back(q);
                elevated(requests);
            }
            else if (cmd == id_update)
            {
                // Through the elevated copy, which shows the request and sends it once confirmed: the service
                // installs the version named, if it is the one staged.
                json requests = json::array(), q = json::object();
                q["type"] = "update_apply";
                q["version"] = offered;
                requests.push_back(q);
                elevated(requests);
            }
            return 0;
        }
        return DefWindowProcW(h, msg, wp, lp);
    }

    // Copies a secret to the clipboard, kept out of the history of the clipboard, of its synchronization with the
    // cloud and of the programs that watch it; false when it could not be copied.
    bool to_clipboard(const std::string& value)
    {
        const std::wstring w = widen(value);
        if (!OpenClipboard(nullptr))
            return false;
        EmptyClipboard();
        bool copied = false;
        HGLOBAL g = GlobalAlloc(GMEM_MOVEABLE, (w.size() + 1) * sizeof(wchar_t));
        if (g)
        {
            void* p = GlobalLock(g);
            std::memcpy(p, w.c_str(), (w.size() + 1) * sizeof(wchar_t));
            GlobalUnlock(g);
            copied = SetClipboardData(CF_UNICODETEXT, g) != nullptr;
            if (!copied)
                GlobalFree(g);
        }
        const auto mark = [](const wchar_t* format) {
            const UINT id = RegisterClipboardFormatW(format);
            HGLOBAL d = id ? GlobalAlloc(GMEM_MOVEABLE, sizeof(DWORD)) : nullptr;
            if (!d)
                return;
            *static_cast<DWORD*>(GlobalLock(d)) = 0;
            GlobalUnlock(d);
            if (!SetClipboardData(id, d))
                GlobalFree(d);
        };
        if (copied)
        {
            mark(L"ExcludeClipboardContentFromMonitorProcessing");
            mark(L"CanIncludeInClipboardHistory");
            mark(L"CanUploadToCloudClipboard");
        }
        CloseClipboard();
        return copied;
    }

    // The button of the window that makes each request, which the confirmation names.
    /*
        The requests the window sends through the elevated copy, the label of their button and the members each
        one carries besides its type, and no other: what the confirmation shows is all that is sent, a request
        whose button never sends a member, as "force", being refused.
    */
    struct request_form
    {
        const char* label;
        std::set<std::string> members;
    };

    const request_form* form_of(const std::string& type)
    {
        static const std::map<std::string, request_form> forms = {
            {"policy", {"save_policy", {"fields", "read"}}}, {"master_create", {"create", {"master"}}},
            {"master_accept", {"assign", {"key"}}}, {"master_exclude", {"exclude", {"key"}}},
            {"master_readmit", {"readmit", {"identity"}}}, {"master_pause", {"pause", {"session"}}},
            {"master_resume", {"resume", {"session"}}}, {"master_become", {"lead", {}}},
            {"master_version", {"new_version", {"session", "master"}}},
            {"master_assign", {"assign", {"identity", "session"}}}, {"master_destroy", {"destroy_schema", {"session"}}},
            {"master_teacher", {"assign_teacher", {"key", "rank"}}},
            {"master_pin", {"follow", {"fingerprint"}}}, {"student_computer", {"save_computer", {"name", "available"}}},
            {"update_apply", {"apply_update", {"version"}}}, {"update_download", {"download_update", {"version"}}},
            {"master_key", {"show_key", {}}},
            {"master_dissolve", {"dissolve", {"session"}}}, {"master_export", {"export", {"folder", "session"}}},
            {"master_purge", {"purge", {"session"}}}, {"student_join", {"join", {"student"}}},
            {"student_leave", {"leave", {}}},
            {"inventory", {"inventory", {}}}, {"relay", {"save", {"settings"}}},
            {"distillation_start", {"generate", {"teachers", "settings", "data_folder"}}},
            {"distillation_stop", {"stop_generation", {}}}, {"distillation_clear", {"clear_generation", {}}},
        };
        const auto it = forms.find(type);
        return it == forms.end() ? nullptr : &it->second;
    }

    const char* label_of(const std::string& type)
    {
        const request_form* form = form_of(type);
        return form ? form->label : nullptr;
    }

    // Whether a request carries the members of its form alone, a subscription asked without any setting and the
    // settings of a relay its address and its grant alone.
    bool in_form(const json& q)
    {
        const request_form* form = form_of(q["type"].as_string());
        if (!form)
            return false;
        for (const auto& kv : q.items())
            if (kv.first != "type" && !form->members.count(kv.first))
                return false;
        if (q.contains("student") && !(q["student"].is_object() && q["student"].size() == 0))
            return false;
        if (q.contains("settings") && q["type"].as_string() == "relay")
            for (const auto& kv : q["settings"].items())
                if (kv.first != "url" && kv.first != "grant")
                    return false;
        return true;
    }

    int run_requests(const std::wstring& name)
    {
        // The pipe the window named: its prefix and 32 hexadecimal digits.
        const std::wstring prefix = L"\\\\.\\pipe\\albireo-training-elevated-";
        if (name.size() != prefix.size() + 32 || name.compare(0, prefix.size(), prefix) != 0 ||
                name.find_first_not_of(L"0123456789abcdef", prefix.size()) != std::wstring::npos)
            return 2;
        HANDLE pipe = CreateFileW(name.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING,
            SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, nullptr);
        if (pipe == INVALID_HANDLE_VALUE)
            return 2;
        std::string payload;
        char buffer[65536];
        DWORD n = 0;
        while (payload.size() < (1u << 20) && ReadFile(pipe, buffer, sizeof(buffer), &n, nullptr) && n > 0)
            payload.append(buffer, n);
        CloseHandle(pipe);
        const json requests = json::parse_or_null(payload);
        // One request of a button, or the acceptances of the requests a master keeps.
        if (!requests.is_array() || requests.size() == 0 || requests.size() > 64)
            return 2;
        /*
            The computers the requests name, by their keys or their identities, as the service lists them to this
            administrator: what the confirmation shows of them comes from there, never from the window that wrote
            the requests. A computer the service no longer lists is refused.
        */
        json listing;
        for (const json& q : requests.elements())
        {
            const std::string type = q["type"].as_string();
            if (listing.is_null() && (type == "master_accept" || type == "master_exclude" || type == "master_readmit" ||
                    type == "master_assign" || type == "master_teacher" || q.contains("session")))
            {
                json status = json::object();
                status["type"] = "status";
                if (!ask_service(status, listing))
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
            }
        }
        const json& read = listing;
        const json& roles = read["roles"];
        const auto listed = [&roles](const json& q) -> const json* {
            if (q["type"].as_string() == "master_readmit")
            {
                for (const json& k : roles["students"].elements())
                    if (k["excluded"].as_bool(false) && k["identity"].as_string() == q["identity"].as_string())
                        return &k;
                return nullptr;
            }
            // A computer assigned to a schema: one the pool knows, or one whose request waits in a session of it.
            if (q["type"].as_string() == "master_assign")
            {
                for (const json& k : roles["students"].elements())
                    if (!k["excluded"].as_bool(false) && k["identity"].as_string() == q["identity"].as_string())
                        return &k;
                for (const json& s : roles["schemas"].elements())
                    for (const json& p : s["pending"].elements())
                        if (p["identity"].as_string() == q["identity"].as_string())
                            return &p;
                return nullptr;
            }
            const std::string key = q["key"].as_string();
            for (const json& s : roles["schemas"].elements())
                for (const char* list : {"pending", "pool"})
                    for (const json& p : s[list].elements())
                        if (!key.empty() && p["key"].as_string() == key)
                            return &p;
            return nullptr;
        };
        // The schema a request names by its session, as the service lists it.
        const auto schema_named = [&roles](const json& q) -> std::string {
            for (const json& s : roles["schemas"].elements())
                if (s["session"].as_string() == q["session"].as_string())
                    return s["schema"].as_string() + ", " +
                        narrow(say("schema_version", {{L"{n}", std::to_wstring(s["version"].as_int(1))}})) + ", " +
                        s["session"].as_string().substr(0, 8) +
                        (s["destroyed"].as_bool(false) ? ", " + narrow(tr("schema_destroyed")) : std::string());
            return std::string();
        };
        std::wstring summary;
        for (const json& q : requests.elements())
        {
            const std::string type = q["type"].as_string();
            if (!q.is_object() || !in_form(q) || (requests.size() > 1 && type != "master_accept"))
                return 2;
            summary += L"\r\n\r\n" + tr(label_of(type));
            // What the request carries, and what a grant names.
            json shown_values = json::object();
            if (type == "policy")
                shown_values = q["fields"];
            else if (type == "master_create" || type == "master_version")
                shown_values = q["master"];
            else if (type == "master_pin")
                shown_values["master_fingerprint"] = q["fingerprint"].as_string();
            else if (type == "master_accept" || type == "master_exclude" || type == "master_readmit" ||
                     type == "master_assign" || type == "master_teacher")
            {
                const json* who = listed(q);
                if (who == nullptr)
                {
                    MessageBoxW(nullptr, tr("student_gone").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                shown_values["name"] = (*who)["name"].as_string();
                shown_values["identity"] = (*who)["identity"].as_string();
                if (type != "master_readmit" && type != "master_assign")
                    shown_values["key"] = q["key"].as_string();
                // The teacher by its rank in the list of the schema of the member, from 1, or the draw.
                if (type == "master_teacher")
                    shown_values["teacher"] = q["rank"].as_int(-1) < 0 ? narrow(tr("teacher_draw")) :
                        std::to_string(q["rank"].as_int(0) + 1);
            }
            // The schema a request acts on, which the service has to list, beside what the request shows besides.
            if (q.contains("session"))
            {
                const std::string named = schema_named(q);
                if (named.empty())
                {
                    MessageBoxW(nullptr, tr("schema_gone").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                shown_values["schema"] = named;
            }
            if (type == "update_apply" || type == "update_download")
                shown_values["version"] = q["version"].as_string();
            else if (type == "student_computer")
            {
                shown_values["name"] = q["name"].as_string();
                shown_values["available"] = q["available"].as_bool(true);
            }
            else if (type == "relay")
            {
                shown_values["url"] = q["settings"]["url"].as_string();
                const std::string grant = q["settings"]["grant"].as_string();
                if (grant.empty())
                    shown_values["grant"] = "-";
                else
                {
                    // What the grant holds, read without its signature, which the relay checks.
                    try
                    {
                        const relay_grant g = read_grant(grant);
                        shown_values["grant"] = g.name + ", installation " + g.installation + ", relay " + g.relay +
                            ", until " + iso_time(g.expires);
                    }
                    catch (const std::exception&)
                    {
                        shown_values["grant"] = "(not a grant)";
                    }
                }
            }
            else if (type == "master_export")
                shown_values["folder"] = q["folder"].as_string();
            else if (type == "distillation_start")
            {
                shown_values["teachers"] = q["teachers"];
                shown_values["settings"] = q["settings"];
                if (q.contains("data_folder"))
                    shown_values["data_folder"] = q["data_folder"];
            }
            for (const auto& kv : shown_values.items())
                summary += L"\r\n  " + widen(kv.first) + L": " +
                    widen(kv.second.is_string() ? kv.second.as_string() : kv.second.dump());
        }
        if (MessageBoxW(nullptr, (tr("confirm") + summary).c_str(), L"Albireo-Training",
                MB_OKCANCEL | MB_ICONQUESTION | MB_DEFBUTTON2) != IDOK)
            return 1;
        std::wstring message;
        int code = 0;
        for (json q : requests.elements())
        {
            if (q["type"].as_string() == "policy")
            {
                // The fields of the window over the current policy, which an administrator reads whole.
                json status = json::object(), current, request = json::object();
                status["type"] = "status";
                if (!ask_service(status, current))
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                // Without the current policy, read whole by this administrator, nothing is saved; nor over a policy
                // that changed since the window read it, which the window shows again.
                if (!current["policy"].is_object() || !current["policy"]["included_folders"].is_array())
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                // The window read the whole policy when it sends the folders, and the form the service gives the
                // accounts of other users otherwise: the same form is fingerprinted here.
                const json& whole = current["policy"];
                const json read = q["fields"].contains("included_folders") ? whole : policy_seen_by_accounts(whole);
                if (q["read"].as_string() != sha256_hex(read.dump()))
                {
                    MessageBoxW(nullptr, tr("policy_changed").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                json policy = current["policy"];
                for (const auto& kv : q["fields"].items())
                    policy[kv.first] = kv.second;
                if (policy["import_folder"].as_string().empty())
                    policy.erase("import_folder");
                request["type"] = "policy";
                request["policy"] = policy;
                q = request;
            }
            json reply;
            if (!ask_service(q, reply))
            {
                MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                return 1;
            }
            if (reply.contains("error") && reply["force_possible"].as_bool(false) &&
                    MessageBoxW(nullptr, (widen(reply["error"].as_string()) + L"\r\n\r\n" + tr("force")).c_str(),
                        L"Albireo-Training", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) == IDYES)
            {
                q["force"] = true;
                if (!ask_service(q, reply))
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
            }
            if (reply.contains("error"))
            {
                message += widen(reply["error"].as_string()) + L"\r\n";
                code = 1;
            }
            else if (reply.contains("fingerprint") && !reply["fingerprint"].as_string().empty())
            {
                // The fingerprint of the identity just drawn: what every student of this infrastructure
                // pins, and what the master publishes beside its component.
                const std::string named = reply["fingerprint"].as_string();
                message += to_clipboard(named) ? tr("key_copied") + L"\r\n" :
                    tr("key_not_copied") + L"\r\n" + widen(named) + L"\r\n";
            }
        }
        MessageBoxW(nullptr, (message.empty() ? tr("done") : message).c_str(), L"Albireo-Training",
            code ? MB_ICONERROR : MB_ICONINFORMATION);
        return code;
    }

    int run_admin(const std::wstring& what)
    {
        if (what.compare(0, 6, L"-pipe ") == 0)
            return run_requests(what.substr(6));
        json request = json::object(), reply;
        if (what == L"enable on" || what == L"enable off")
        {
            request["type"] = "enable";
            request["on"] = what == L"enable on";
        }
        else if (what == L"selftest")
        {
            request["type"] = "selftest";
        }
        else
        {
            return 2;
        }
        if (!ask_service(request, reply))
        {
            MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
            return 1;
        }
        if (what == L"selftest")
            MessageBoxW(nullptr, widen(reply.dump()).c_str(), L"Albireo-Training", MB_ICONINFORMATION);
        return reply.contains("error") ? 1 : 0;
    }
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR command_line, int)
{
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_APPLICATION_DIR);
    const std::wstring args = command_line ? command_line : L"";
    if (args.compare(0, 8, L"--admin ") == 0)
        return run_admin(args.substr(8));
    const bool open = args.find(L"--open") != std::wstring::npos;
    // The version an update replaced (--updated <version>, digits and dots), which the new icon tells once.
    std::string updated;
    const size_t flag = args.find(L"--updated ");
    if (flag != std::wstring::npos)
    {
        const std::wstring v = args.substr(flag + 10, args.find(L' ', flag + 10) - flag - 10);
        if (!v.empty() && v.size() <= 32 && v.find_first_not_of(L"0123456789.") == std::wstring::npos)
            updated = narrow(v);
    }
    HANDLE single = CreateMutexW(nullptr, TRUE, L"Local\\AlbireoTrainingTray");
    if (single != nullptr && GetLastError() == ERROR_ALREADY_EXISTS && args.find(L"--replace") != std::wstring::npos)
    {
        // The icon of the former program leaves its place: it ends at this message, and its mutex comes here.
        const HWND running = find_tray();
        if (running != nullptr)
            PostMessageW(running, replace_message, 0, 0);
        const DWORD taken = WaitForSingleObject(single, 15000);
        if (taken != WAIT_OBJECT_0 && taken != WAIT_ABANDONED)
        {
            CloseHandle(single);
            return 0;
        }
    }
    else if (single == nullptr || GetLastError() == ERROR_ALREADY_EXISTS)
    {
        /*
            The icon is already at work in this session: it shows its window where this start asks for it,
            so that the installer and a start by hand reach the window of the instance that holds the icon.
            A mutex that cannot be taken says the same: one icon to a session, whatever its rights. The
            instance at work takes its mutex before it creates its window, so the window is waited for.
        */
        if (single != nullptr) CloseHandle(single);
        for (int wait = 0; open && wait < 30; ++wait)
        {
            const HWND running = find_tray();
            if (running != nullptr)
            {
                AllowSetForegroundWindow(ASFW_ANY);
                PostMessageW(running, open_message, 0, 0);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return 0;
    }
    ui::init();
    albireo::set_ui_language(language_code());
    WNDCLASSW wc = {};
    wc.lpfnWndProc = tray_proc;
    wc.hInstance = instance;
    wc.lpszClassName = tray_class;
    RegisterClassW(&wc);
    /*
        A window that is never shown, at the top level so that the broadcast of TaskbarCreated reaches it when
        Explorer starts again; the shell sends it to a process of a lower level of integrity as well.
    */
    HWND tray = CreateWindowExW(WS_EX_TOOLWINDOW, wc.lpszClassName, L"Albireo-Training", WS_OVERLAPPED, 0, 0, 0, 0,
        nullptr, nullptr, instance, nullptr);
    ChangeWindowMessageFilterEx(tray, taskbar_created, MSGFLT_ALLOW, nullptr);
    icon.updated_from = updated;
    add_icon(tray);
    read_state();
    SetTimer(tray, state_timer, state_ms, nullptr);
    std::thread a(agent);
    // The window opens from the loop of messages, which answers the service while it fills.
    if (open)
        PostMessageW(tray, open_message, 0, 0);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0)
    {
        // The keyboard goes through the pages: the tabulation moves from one control to the next, the
        // space turns a switch over and presses a button.
        if (window != nullptr && IsDialogMessageW(window, &msg)) continue;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    ending = true;
    a.join();
    Shell_NotifyIconW(NIM_DELETE, &icon.nid);
    if (single)
    {
        ReleaseMutex(single);
        CloseHandle(single);
    }
    return 0;
}
