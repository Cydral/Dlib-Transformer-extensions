// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training: the icon of the component in the notification area, its window and the agent of
    the session.
        albireo-training                 the icon, started in every session by the Run key
        albireo-training --admin <what>  an elevated action sent to the service: "enable on",
                                         "enable off" or "selftest"; started by the window through
                                         the elevation prompt of Windows
        albireo-training --admin -pipe <name>
                                         elevated requests of the roles and of the settings, a JSON
                                         array that the window writes in the pipe it named, which
                                         SYSTEM and the elevated administrators alone open, once it
                                         checked that the client is the copy it started: the key of
                                         an organization and the grant of an operator never reach
                                         a command line. The copy shows what the requests do and
                                         sends them once the administrator confirms, then shows
                                         their answers (the key of an organization copied to the
                                         clipboard, kept out of its history and of its cloud)
    The agent reports to the service, every 500 ms, the age of the last input of the session
    (GetLastInputInfo) and whether a program runs in full screen or a presentation is shown
    (SHQueryUserNotificationState). Closing the icon ends the agent: the service then counts the
    session as active and computes nothing while it stays open.
    The window shows the tabs State, Workspace, Resources, Master, Student, Observation and Settings in
    the language of Windows among English, French, German, Italian and Spanish, refreshed every second
    while it is visible, a text being replaced only when it changes. The tabs of the roles carry the
    fields and the buttons of their requests: create a session, accept its requests, give the key of
    its organization, dissolve it, export its model and purge it; join a session by the key of its
    organization, leave it, take an inventory; the address of the relay and the grant of its operator.
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commctrl.h>
#include <sddl.h>
#include <shellapi.h>
#include <windowsx.h>
#include <shlobj.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cwctype>
#include <map>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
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

using namespace albireo;
using namespace albireo::training;

namespace
{
    const UINT tray_message = WM_APP + 1;
    // An instance started again asks the one at work to show its window, and leaves.
    const UINT open_message = WM_APP + 2;
    const wchar_t* const tray_class = L"AlbireoTrainingTray";
    const UINT_PTR refresh_timer = 1;
    enum { id_open = 100, id_quit, id_tab, id_text, id_enable, id_disable, id_selftest,
           id_field0 = 200, id_action0 = 300 };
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
            {"tab_role", {"Role", "R\xC3\xB4le", "Rolle", "Ruolo", "Rol"}},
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
            {"field_visibility", {"Visibility", "Visibilit\xC3\xA9", "Sichtbarkeit", "Visibilit\xC3\xA0",
                               "Visibilidad"}},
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
            {"organization_key", {"Key of the organization", "Cl\xC3\xA9 de l'organisation",
                                  "Schl\xC3\xBCssel der Organisation", "Chiave dell'organizzazione",
                                  "Clave de la organizaci\xC3\xB3n"}},
            {"relay_url", {"Address of the relay", "Adresse du relais", "Adresse des Relais", "Indirizzo del relay",
                           "Direcci\xC3\xB3n del relevo"}},
            {"grant", {"Grant of the operator", "Autorisation de l'op\xC3\xA9rateur", "Berechtigung des Betreibers",
                       "Autorizzazione dell'operatore", "Autorizaci\xC3\xB3n del operador"}},
            {"create", {"Create the session", "Cr\xC3\xA9" "er la session", "Sitzung erstellen", "Crea la sessione",
                        "Crear la sesi\xC3\xB3n"}},
            {"accept", {"Accept the requests", "Accepter les demandes", "Anfragen annehmen", "Accetta le richieste",
                        "Aceptar las solicitudes"}},
            {"show_key", {"Copy the key", "Copier la cl\xC3\xA9", "Schl\xC3\xBCssel kopieren", "Copia la chiave",
                          "Copiar la clave"}},
            {"dissolve", {"Dissolve", "Dissoudre", "Aufl\xC3\xB6sen", "Sciogli", "Disolver"}},
            {"export", {"Export the model", "Exporter le mod\xC3\xA8le", "Modell exportieren", "Esporta il modello",
                        "Exportar el modelo"}},
            {"purge", {"Purge", "Purger", "Bereinigen", "Elimina", "Purgar"}},
            {"join", {"Join", "Rejoindre", "Beitreten", "Unisciti", "Unirse"}},
            {"leave", {"Leave", "Quitter", "Verlassen", "Lascia", "Abandonar"}},
            {"inventory", {"Take an inventory", "Faire l'inventaire", "Inventur starten", "Fai l'inventario",
                           "Hacer el inventario"}},
            {"save", {"Save", "Enregistrer", "Speichern", "Salva", "Guardar"}},
            {"key_copied", {"The key of the organization is in the clipboard; give it to the students of the "
                            "session.",
                            "La cl\xC3\xA9 de l'organisation est dans le presse-papiers ; donnez-la aux "
                            "\xC3\xA9l\xC3\xA8ves de la session.",
                            "Der Schl\xC3\xBCssel der Organisation ist in der Zwischenablage; geben Sie ihn den "
                            "Sch\xC3\xBClern.",
                            "La chiave dell'organizzazione \xC3\xA8 negli appunti; datela agli studenti della "
                            "sessione.",
                            "La clave de la organizaci\xC3\xB3n est\xC3\xA1 en el portapapeles; d\xC3\xA9sela a los "
                            "alumnos."}},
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
            {"yes_no", {"Answer yes or no for the fictive values.", "R\xC3\xA9pondez oui ou non pour les valeurs "
                        "fictives.", "Antworten Sie ja oder nein f\xC3\xBCr die fiktiven Werte.",
                        "Rispondete s\xC3\xAC o no per i valori fittizi.",
                        "Responda s\xC3\xAD o no para los valores ficticios."}},
            {"key_not_copied", {"The key could not be copied; here it is:", "La cl\xC3\xA9 n'a pas pu \xC3\xAA"
                                "tre copi\xC3\xA9" "e ; la voici :", "Der Schl\xC3\xBCssel konnte nicht kopiert "
                                "werden:", "Impossibile copiare la chiave:", "No se pudo copiar la clave:"}},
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
            {"visibility", {"Visibility (organization, public)",
                            "Visibilit\xC3\xA9 (organization, public)",
                            "Sichtbarkeit (organization, public)",
                            "Visibilit\xC3\xA0 (organization, public)",
                            "Visibilidad (organization, public)"}},
            {"objective", {"Objective (foundation, distillation)",
                           "Objectif (foundation, distillation)",
                           "Ziel (foundation, distillation)",
                           "Obiettivo (foundation, distillation)",
                           "Objetivo (foundation, distillation)"}},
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
            {"teachers_list", {"Models of Albireo",
                               "Mod\xC3\xA8les d'Albireo",
                               "Modelle von Albireo",
                               "Modelli di Albireo",
                               "Modelos de Albireo"}},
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
            {"albireo_models", {"Generative models of Albireo, to name as teachers by their identifier:",
                                "Mod\xC3\xA8les g\xC3\xA9n\xC3\xA9ratifs d'Albireo, \xC3\xA0 nommer comme "
                                "enseignants par leur identifiant :",
                                "Generative Modelle von Albireo, als Lehrer mit ihrer Kennung anzugeben:",
                                "Modelli generativi di Albireo, da indicare come insegnanti con il loro "
                                "identificativo:",
                                "Modelos generativos de Albireo, que se indican como profesores por su "
                                "identificador:"}},
            {"general_note", {"During the generation, Albireo serves each teacher it does not serve yet as its "
                              "general model, then takes back its own.",
                              "Pendant la g\xC3\xA9n\xC3\xA9ration, Albireo sert comme mod\xC3\xA8le "
                              "g\xC3\xA9n\xC3\xA9ral chaque enseignant qu'il ne sert pas d\xC3\xA9j\xC3\xA0, puis "
                              "reprend le sien.",
                              "W\xC3\xA4hrend der Erzeugung verwendet Albireo jeden Lehrer, den es noch nicht "
                              "bereitstellt, als allgemeines Modell und danach wieder sein eigenes.",
                              "Durante la generazione, Albireo usa come modello generale ogni insegnante che non "
                              "serve gi\xC3\xA0, poi riprende il proprio.",
                              "Durante la generaci\xC3\xB3n, Albireo usa como modelo general cada profesor que "
                              "a\xC3\xBAn no sirve y luego recupera el suyo."}},
            {"no_teacher", {"Name one teacher at least, by its identifier among the models of Albireo.",
                            "Nommez au moins un enseignant, par son identifiant parmi les mod\xC3\xA8les d'Albireo.",
                            "Geben Sie mindestens einen Lehrer mit seiner Kennung unter den Modellen von Albireo an.",
                            "Indicate almeno un insegnante con il suo identificativo tra i modelli di Albireo.",
                            "Indique al menos un profesor por su identificador entre los modelos de Albireo."}},
            {"bad_choice", {"Check the fields: visibility is organization or public, objective foundation or "
                            "distillation, and the weights of the teachers are numbers.",
                            "V\xC3\xA9rifiez les champs : la visibilit\xC3\xA9 vaut organization ou public, "
                            "l'objectif foundation ou distillation, et les poids des enseignants sont des nombres.",
                            "Pr\xC3\xBC" "fen Sie die Felder: Sichtbarkeit organization oder public, Ziel foundation "
                            "oder distillation, Gewichte der Lehrer als Zahlen.",
                            "Controllate i campi: visibilit\xC3\xA0 organization o public, obiettivo foundation o "
                            "distillation, pesi degli insegnanti numerici.",
                            "Revise los campos: visibilidad organization o public, objetivo foundation o "
                            "distillation, y los pesos de los profesores son n\xC3\xBAmeros."}},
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

    // The fields and the buttons of the tabs of the roles: each belongs to one tab, and shows with it.
    struct field
    {
        int tab;
        const char* label;
        const char* initial;
        HWND caption = nullptr, edit = nullptr;
        std::wstring filled;    // the value of the policy last written in the field
    };
    struct action
    {
        int tab;
        const char* label;
        HWND button = nullptr;
    };
    std::vector<field> fields = {
        {tab_data, "included_folders", ""}, {tab_data, "excluded_folders", ""}, {tab_data, "import_folder", ""},
        {tab_data, "max_file_mb", "64"}, {tab_data, "pseudonymize", "yes"}, {tab_data, "import_pseudonymize", "yes"},
        {tab_master, "title", "Albireo-Training"}, {tab_master, "rounds", "40"},
        {tab_master, "round_minutes", "60"}, {tab_master, "min_students", "2"},
        {tab_master, "architecture", "cygnus-s"}, {tab_master, "visibility", "organization"},
        {tab_master, "objective", "foundation"}, {tab_master, "data_folder", ""},
        {tab_master, "teachers", ""}, {tab_master, "dialogues", "500"}, {tab_master, "languages", "fr;en"},
        {tab_student, "organization_key", ""},
        {tab_settings, "relay_url", "https://cydral-technology.eu/api/training/v1/"}, {tab_settings, "grant", ""},
    };
    std::vector<action> actions = {
        {tab_data, "save_policy"},
        {tab_master, "create"}, {tab_master, "accept"}, {tab_master, "show_key"}, {tab_master, "dissolve"},
        {tab_master, "export"}, {tab_master, "purge"}, {tab_master, "teachers_list"}, {tab_master, "generate"},
        {tab_master, "stop_generation"}, {tab_master, "clear_generation"},
        {tab_student, "join"}, {tab_student, "leave"}, {tab_student, "inventory"},
        {tab_settings, "save"},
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
            // A field of the status, a round of the session named an iteration, as the labels and the website say.
            const auto line = [](const json& o, const char* name) {
                std::string label = name;
                const size_t round = label.find("round");
                if (round != std::string::npos)
                    label.replace(round, 5, "iteration");
                return o.contains(name) ? widen(label + ": " +
                    (o[name].is_string() ? o[name].as_string() : o[name].dump())) + L"\r\n" : std::wstring();
            };
            if (tab == tab_master)
            {
                if (!roles.contains("master"))
                    return tr("no_master") + distillation_text(s["distillation"]);
                const json& m = roles["master"];
                for (const char* name : {"title", "session", "kind", "architecture", "objective", "data_shares",
                                         "data_bytes", "created", "create_error", "ended", "end_reason", "rounds",
                                         "rounds_planned", "members", "queued", "orders", "digest", "last_error"})
                    t += line(m, name);
                const json& pending = m["pending"];
                if (pending.size() > 0)
                {
                    t += L"\r\nrequests:\r\n";
                    for (const json& q : pending.elements())
                        t += L"  " + widen(q["key"].as_string()) + L"  memory " +
                             std::to_wstring(q["memory_mb"].as_int()) + L" MB\r\n";
                }
                t += L"\r\niterations:\r\n";
                for (const json& r : m["last_rounds"].elements())
                {
                    wchar_t b[200];
                    swprintf(b, 200, L"  %lld  %s  updates %lld  evaluations %lld  loss %s\r\n", r["round"].as_int(),
                        r["accepted"].as_bool() ? L"accepted" : L"rejected", r["updates"].as_int(),
                        r["evaluations"].as_int(), r.contains("validated") ?
                            std::to_wstring(r["validated"].as_double()).c_str() : L"-");
                    t += b;
                }
                t += distillation_text(s["distillation"]);
            }
            else if (tab == tab_student)
            {
                if (roles.contains("student"))
                {
                    const json& st = roles["student"];
                    for (const char* name : {"title", "session", "architecture", "subscribed", "accepted", "round",
                                             "local_loss", "corpus_documents", "epsilon", "queued", "digest",
                                             "leaving", "ending", "end_reason", "last_error"})
                        t += line(st, name);
                }
                else
                    t = tr("no_student") + L"\r\n";
                if (roles.contains("last_student"))
                {
                    t += L"\r\nlast subscription:\r\n";
                    for (const char* name : {"title", "end_reason", "round", "digest", "local_loss"})
                        t += L"  " + line(roles["last_student"], name);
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
        const std::wstring w = field_text(label);
        wchar_t* end = nullptr;
        const long long v = std::wcstoll(w.c_str(), &end, 10);
        return end && *end == L'\0' && !w.empty() ? v : fallback;
    }

    void show_tab_controls(int tab)
    {
        for (const field& f : fields)
        {
            ShowWindow(f.caption, f.tab == tab ? SW_SHOW : SW_HIDE);
            ShowWindow(f.edit, f.tab == tab ? SW_SHOW : SW_HIDE);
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
        policy_read = sha256_hex(p.dump());
        policy_filled = true;
    }

    void refresh()
    {
        if (!window || !IsWindowVisible(window)) return;
        json s, request = json::object();
        request["type"] = "status";
        if (!ask_service(request, s)) s = json();
        last_status = s;
        if (!policy_filled || (s["policy"].is_object() && sha256_hex(s["policy"].dump()) != policy_read))
            fill_policy_fields(s["policy"]);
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

    // A choice typed in a field: its text without spaces around, in lower case.
    std::string typed_choice(const char* label)
    {
        std::wstring w = field_text(label);
        while (!w.empty() && w.front() == L' ') w.erase(w.begin());
        while (!w.empty() && w.back() == L' ') w.pop_back();
        for (wchar_t& c : w) c = static_cast<wchar_t>(std::towlower(c));
        return narrow(w);
    }

    // The generative models of Albireo, which an administrator reads without elevation, to name the teachers.
    void show_teachers()
    {
        json request = json::object(), reply;
        request["type"] = "distillation_models";
        if (!ask_service(request, reply))
        {
            MessageBoxW(window, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
            return;
        }
        if (reply.contains("error"))
        {
            MessageBoxW(window, widen(reply["error"].as_string()).c_str(), L"Albireo-Training", MB_ICONERROR);
            return;
        }
        std::wstring list = tr("albireo_models") + L"\r\n";
        for (const json& m : reply["models"].elements())
        {
            wchar_t size[64];
            swprintf(size, 64, L"%.1f GB", m["size"].as_double(0) / 1e9);
            list += L"\r\n" + widen(m["id"].as_string()) + L"   (" + widen(m["publisher"].as_string()) + L", " +
                widen(m["license"].as_string()) + L", " + size + L", " + tr(m["installed"].as_bool(false) ?
                "installed" : "to_download") + (m["served"].as_bool(false) ? L", " + tr("served") : std::wstring()) +
                L")";
        }
        list += L"\r\n\r\n" + tr("general_note");
        MessageBoxW(window, list.c_str(), L"Albireo-Training", MB_ICONINFORMATION);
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
            q["type"] = "policy";
            q["fields"] = p;
            q["read"] = policy_read;
            requests.push_back(q);
        }
        else if (label == "create")
        {
            json m = json::object();
            const std::string title = narrow(field_text("title"));
            const std::string architecture = typed_choice("architecture"), visibility = typed_choice("visibility"),
                objective = typed_choice("objective"), folder = narrow(field_text("data_folder"));
            if ((visibility != "organization" && visibility != "public") ||
                (objective != "foundation" && objective != "distillation"))
            {
                MessageBoxW(window, tr("bad_choice").c_str(), L"Albireo-Training", MB_ICONERROR);
                return;
            }
            m["title"] = title.empty() ? std::string("Albireo-Training") : title;
            m["architecture"] = architecture.empty() ? std::string("cygnus-s") : architecture;
            m["visibility"] = visibility;
            m["objective"] = objective;
            if (!folder.empty())
                m["data_folder"] = folder;
            m["rounds"] = std::max<long long>(1, field_number("rounds", 40));
            m["round_seconds"] = std::max<long long>(60, 60 * field_number("round_minutes", 60));
            m["min_students"] = std::max<long long>(1, field_number("min_students", 2));
            m["inner_steps"] = 20;
            q["type"] = "master_create";
            q["master"] = m;
            requests.push_back(q);
        }
        else if (label == "accept")
        {
            // Every request the master keeps for a decision.
            const json& roles = last_status["roles"];
            if (roles.is_object() && roles.contains("master"))
                for (const json& p : roles["master"]["pending"].elements())
                {
                    json a = json::object();
                    a["type"] = "master_accept";
                    a["key"] = p["key"].as_string();
                    requests.push_back(a);
                }
        }
        else if (label == "teachers_list")
        {
            show_teachers();
            return;
        }
        else if (label == "generate")
        {
            // The teachers as model or model:weight, separated by semicolons; the length of the answers and of the
            // passages after the window of the architecture.
            json teachers = json::array();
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
                    {
                        MessageBoxW(window, tr("bad_choice").c_str(), L"Albireo-Training", MB_ICONERROR);
                        return;
                    }
                    teacher["weight"] = weight;
                }
                teachers.push_back(teacher);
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
        else if (label == "dissolve") { q["type"] = "master_dissolve"; requests.push_back(q); }
        else if (label == "purge") { q["type"] = "master_purge"; requests.push_back(q); }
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
            requests.push_back(q);
        }
        else if (label == "join")
        {
            json st = json::object();
            st["organization_key"] = narrow(field_text("organization_key"));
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
        const int top = sc(h, 78) + i * sc(h, 34);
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
        for (int i = 0; i < tab_count; ++i)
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
            card_line(dc, h, box, 1, tr("field_visibility"), value_of(role, "kind"));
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

    void paint_state_page(HDC dc, HWND h, const RECT& c, int top)
    {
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

        const int row = top + tall + gap, small = sc(h, 92), third = (c.right - c.left - 2 * gap) / 3;
        const json& r = s["readings"];
        for (int i = 0; i < 3; ++i)
        {
            RECT box = {c.left + i * (third + gap), row, c.left + i * (third + gap) + third, row + small};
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
        else
        {
            // The pages that keep their text and their fields: one card holds them.
            RECT box = {area.left, top, area.right, area.bottom};
            card(dc, box, color_card, color_edge);
        }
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
        ShowWindow(text, state ? SW_HIDE : SW_SHOW);
        for (HWND b : {enable_button, disable_button, selftest_button})
            ShowWindow(b, state ? SW_SHOW : SW_HIDE);
        const WPARAM normal = reinterpret_cast<WPARAM>(ui::font(h, ui::font_kind::normal));
        const WPARAM note = reinterpret_cast<WPARAM>(ui::font(h, ui::font_kind::note));
        const WPARAM mono = reinterpret_cast<WPARAM>(ui::font(h, ui::font_kind::mono));
        SendMessageW(text, WM_SETFONT, mono, TRUE);
        if (state)
        {
            const int bw = sc(h, 150), bh = sc(h, 32), bottom = c.bottom - bh;
            ui::place(enable_button, c.left, bottom, bw, bh);
            ui::place(disable_button, c.left + bw + sc(h, 8), bottom, bw, bh);
            ui::place(selftest_button, c.left + 2 * (bw + sc(h, 8)), bottom, sc(h, 190), bh);
            return;
        }
        int fields_here = 0, actions_here = 0;
        for (const field& f : fields)
            if (f.tab == current_page) ++fields_here;
        for (const action& a : actions)
            if (a.tab == current_page) ++actions_here;
        const int inner = c.right - c.left - 2 * pad;
        const int columns = std::max(1, std::min(3, inner / sc(h, 230)));
        const int cell = inner / columns;
        const int field_rows = (fields_here + columns - 1) / columns;
        const int action_rows = actions_here > 0 ? 1 : 0;
        const int form = field_rows * sc(h, 50) + action_rows * sc(h, 40) + (fields_here + actions_here ? pad : 0);
        ui::place(text, c.left + pad, top + pad, inner,
            std::max<int>(sc(h, 60), static_cast<int>(c.bottom - top - 2 * pad - form)));
        int k = 0;
        for (field& f : fields)
        {
            if (f.tab != current_page) continue;
            const int x = c.left + pad + (k % columns) * cell;
            const int y = c.bottom - pad - form + (k / columns) * sc(h, 50);
            SendMessageW(f.caption, WM_SETFONT, note, TRUE);
            SendMessageW(f.edit, WM_SETFONT, normal, TRUE);
            ui::place(f.caption, x, y, cell - sc(h, 10), sc(h, 16));
            ui::place(f.edit, x, y + sc(h, 18), cell - sc(h, 10), sc(h, 26));
            ++k;
        }
        int b = 0;
        for (action& a : actions)
        {
            if (a.tab != current_page) continue;
            const int bw = sc(h, 150);
            SendMessageW(a.button, WM_SETFONT, normal, TRUE);
            ui::place(a.button, c.left + pad + b * (bw + sc(h, 8)), c.bottom - pad - sc(h, 32), bw, sc(h, 32));
            ++b;
        }
    }

    void select_page(HWND h, int which)
    {
        if (which < 0 || which >= tab_count || which == current_page) return;
        current_page = which;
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
                enable_button = ui::button(h, tr("enable"), id_enable);
                disable_button = ui::button(h, tr("disable"), id_disable);
                selftest_button = ui::button(h, tr("selftest"), id_selftest);
                for (size_t i = 0; i < fields.size(); ++i)
                {
                    field& f = fields[i];
                    f.caption = ui::label(h, tr(f.label), 0, 0, ui::font_kind::note);
                    f.edit = ui::edit(h, widen(f.initial),
                        static_cast<int>(id_field0 + static_cast<int>(i)));
                    ShowWindow(f.caption, SW_HIDE);
                    ShowWindow(f.edit, SW_HIDE);
                }
                for (size_t i = 0; i < actions.size(); ++i)
                {
                    action& a = actions[i];
                    a.button = ui::button(h, tr(a.label), static_cast<int>(id_action0 + static_cast<int>(i)));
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
                    for (int i = 0; i < tab_count; ++i)
                    {
                        const RECT r = rail_item(h, i);
                        if (y >= r.top && y < r.bottom) { select_page(h, i); break; }
                    }
                return 0;
            }
            case WM_MOUSEMOVE:
            {
                const int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
                int over = -1;
                if (x < rail_width(h))
                    for (int i = 0; i < tab_count; ++i)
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
            case WM_CTLCOLORSTATIC:
            case WM_CTLCOLOREDIT:
            {
                // The fields and the texts sit on the card of their page.
                if (!card_brush) card_brush = CreateSolidBrush(color_card);
                SetBkColor(reinterpret_cast<HDC>(wp), color_card);
                SetTextColor(reinterpret_cast<HDC>(wp),
                    reinterpret_cast<HWND>(lp) == text ? color_ink : color_dim);
                return reinterpret_cast<LRESULT>(card_brush);
            }
            case WM_COMMAND:
                if (LOWORD(wp) == id_enable) admin(L"enable on");
                else if (LOWORD(wp) == id_disable) admin(L"enable off");
                else if (LOWORD(wp) == id_selftest) admin(L"selftest");
                else if (LOWORD(wp) >= id_action0 && LOWORD(wp) < id_action0 + static_cast<int>(actions.size()) &&
                         HIWORD(wp) == BN_CLICKED)
                    on_action(actions[static_cast<size_t>(LOWORD(wp) - id_action0)].label);
                return 0;
            case WM_DPICHANGED:
            {
                const RECT* r = reinterpret_cast<const RECT*>(lp);
                SetWindowPos(h, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                    SWP_NOZORDER | SWP_NOACTIVATE);
                return 0;
            }
            case WM_TIMER:
                refresh();
                return 0;
            case WM_CLOSE:
                ShowWindow(h, SW_HIDE);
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

    LRESULT CALLBACK tray_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
    {
        if (msg == open_message)
        {
            show_window(GetModuleHandleW(nullptr));
            return 0;
        }
        if (msg == tray_message && (LOWORD(lp) == WM_RBUTTONUP || LOWORD(lp) == WM_LBUTTONDBLCLK))
        {
            if (LOWORD(lp) == WM_LBUTTONDBLCLK)
            {
                show_window(GetModuleHandleW(nullptr));
                return 0;
            }
            HMENU menu = CreatePopupMenu();
            AppendMenuW(menu, MF_STRING, id_open, tr("open").c_str());
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_STRING, id_quit, tr("quit").c_str());
            POINT p;
            GetCursorPos(&p);
            SetForegroundWindow(h);
            const UINT cmd = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, p.x, p.y, 0, h, nullptr);
            DestroyMenu(menu);
            if (cmd == id_open) show_window(GetModuleHandleW(nullptr));
            else if (cmd == id_quit) PostQuitMessage(0);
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
    const char* label_of(const std::string& type)
    {
        static const std::map<std::string, const char*> labels = {
            {"policy", "save_policy"}, {"master_create", "create"}, {"master_accept", "accept"},
            {"master_key", "show_key"}, {"master_dissolve", "dissolve"}, {"master_export", "export"},
            {"master_purge", "purge"}, {"student_join", "join"}, {"student_leave", "leave"},
            {"inventory", "inventory"}, {"relay", "save"}, {"distillation_start", "generate"},
            {"distillation_stop", "stop_generation"}, {"distillation_clear", "clear_generation"},
        };
        const auto it = labels.find(type);
        return it == labels.end() ? nullptr : it->second;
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
        json requests = json::parse_or_null(payload);
        // One request of a button, or the acceptances of the requests a master keeps.
        if (!requests.is_array() || requests.size() == 0 || requests.size() > 64)
            return 2;
        std::wstring summary;
        for (const json& q : requests.elements())
        {
            const std::string type = q["type"].as_string();
            if (!q.is_object() || !label_of(type) || (requests.size() > 1 && type != "master_accept"))
                return 2;
            summary += L"\r\n\r\n" + tr(label_of(type));
            // What the request carries: the key of an organization by its beginning alone, and what a grant names.
            json shown_values = json::object();
            if (type == "policy")
                shown_values = q["fields"];
            else if (type == "master_create")
                shown_values = q["master"];
            else if (type == "student_join")
                shown_values["organization_key"] = q["student"]["organization_key"].as_string().substr(0, 8) + "...";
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
            else if (type == "master_accept")
                shown_values["key"] = q["key"].as_string();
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
            else if (reply.contains("organization_key") && !reply["organization_key"].as_string().empty())
            {
                const std::string key = reply["organization_key"].as_string();
                message += to_clipboard(key) ? tr("key_copied") + L"\r\n" :
                    tr("key_not_copied") + L"\r\n" + widen(key) + L"\r\n";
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
    HANDLE single = CreateMutexW(nullptr, TRUE, L"Local\\AlbireoTrainingTray");
    if (single == nullptr || GetLastError() == ERROR_ALREADY_EXISTS)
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
            const HWND running = FindWindowExW(HWND_MESSAGE, nullptr, tray_class, nullptr);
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
    HWND tray = CreateWindowExW(0, wc.lpszClassName, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, instance, nullptr);
    NOTIFYICONDATAW icon = {};
    icon.cbSize = sizeof(icon);
    icon.hWnd = tray;
    icon.uID = 1;
    icon.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    icon.uCallbackMessage = tray_message;
    icon.hIcon = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(IDI_TRAY), IMAGE_ICON,
        GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));
    wcscpy_s(icon.szTip, L"Albireo-Training");
    Shell_NotifyIconW(NIM_ADD, &icon);
    std::thread a(agent);
    // The window opens from the loop of messages, which answers the service while it fills.
    if (open)
        PostMessageW(tray, open_message, 0, 0);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0)
    {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    ending = true;
    a.join();
    Shell_NotifyIconW(NIM_DELETE, &icon);
    if (single) CloseHandle(single);
    return 0;
}
